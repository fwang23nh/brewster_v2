#!/usr/bin/env python
"""Time each stage of the JAX forward model on the device.

The JAX backend runs the whole wavenumber-dependent pipeline as one compiled
function per chunk, so a normal profile only shows the total. This script
compiles each stage on its own (same inputs as the backend uses) and times it
with ``block_until_ready``:

  host prep      jax_prep on the host + copy of the per-call inputs
  lines          gather of the bracketing line-list temperatures + line_mixer
  cia            CIA
  rayleigh       Rayleigh scattering
  hmbff          H- bound-free/free-free and H2- free-free
  clouds         Mie-grid -> working-grid rebinning
  RT             two-stream (gfluxi/dsolver/dtridgl), all patches: the XLA
                 version, and the single Pallas kernel (jax_rt_pallas) for
                 each --blocks size
  whole chunk    the fused pipeline as the backend runs it (sum over chunks)
  compute_spectrum   the backend call, host prep and copies included

Stages fused together can be faster than the sum of the separate stages.
The RT is timed for each --unroll value (lax.scan unroll factor for the
loops over layers); the spectrum must not depend on it.

    python -m benchmarks.profile_jax_stages --R 100000 --w1 3 --w2 18 --ngas 10 \\
        --unroll 1 2 4 8 --json stages.json [--trace jax_trace]

--trace writes a JAX profiler trace of a few calls (open with Perfetto,
https://ui.perfetto.dev, or TensorBoard) for kernel-level detail.
"""

import argparse
import json
import platform
import time

import numpy as np

from tests.forward_model import cases


def _median_time(fn, repeat):
    fn()                                         # compile / warm up
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="mie_lognormal", choices=cases.CASE_NAMES)
    ap.add_argument("--R", type=float, default=100000.0)
    ap.add_argument("--w1", type=float, default=3.0)
    ap.add_argument("--w2", type=float, default=18.0)
    ap.add_argument("--ngas", type=int, default=10)
    ap.add_argument("--nlayers", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=None,
                    help="target chunk size (0 = whole grid; default: platform default)")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--unroll", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--blocks", type=int, nargs="*", default=[64, 128, 256],
                    help="Pallas RT block sizes to try (wavenumbers per program)")
    ap.add_argument("--no-pallas", dest="no_pallas", action="store_true")
    ap.add_argument("--trace", help="directory for a JAX profiler trace")
    ap.add_argument("--json")
    a = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp
    from forward_model.backends import jax_kernels as K
    from forward_model.backends.jax_backend import JaxBackend

    inp = cases.build_case(a.case, R=a.R, w1=a.w1, w2=a.w2, nlayers=a.nlayers, ngas=a.ngas)
    data, state = cases.to_backend_inputs(inp)
    dev = jax.devices()[0]
    jb = JaxBackend(data, chunk_size=a.chunk)
    print(f"case={a.case} R={a.R:g} {a.w1}-{a.w2} um nwave={data.nwave} ngas={a.ngas} "
          f"nlayers={a.nlayers} | {jb.nchunk} chunk(s) x {jb.chunk_size}")
    print(f"JAX {jax.__version__} on {dev.platform}: {dev.device_kind}\n")

    p, _, do_bff = jb._prepare(state)
    h2m = jb._h2m
    sync = jax.block_until_ready

    # ---- stage functions (each compiled separately) ----
    @jax.jit
    def lines_fn(LL, p):
        li = jnp.arange(p["temp"].shape[0])
        return K.line_opacity(LL[li, p["la"]], LL[li, p["lb"]], LL[li, p["lc"]],
                              p["lfac"], p["colfac"])

    @jax.jit
    def cia_fn(CIA, p):
        return K.cia_opacity(CIA, p["ct1"], p["ct2"], p["cfac"], p["camp"], p["fH2"],
                             p["fHe"], p["fH"], p["vmr_ch4"], p["has_ch4"])

    @jax.jit
    def rayl_fn(wn, p):
        return K.rayleigh_opacity(wn, p["cold"], p["gasss"], p["ng"])

    @jax.jit
    def hmbff_fn(wn, p):
        return K.hmbff_opacity(wn, p["temp"], p["press"], p["fH2"], p["fH"],
                               p["fe"], p["fHmin"], p["cold"], h2m)

    @jax.jit
    def cloud_fn(rb1, rb2, rbf, p):
        return K.cloud_rebin(p["mie_ext"], p["mie_scat"], p["mie_cqs"], p["cloudy"],
                             rb1, rb2, rbf)

    def make_rt():
        # a fresh jit object, so it is traced with the current K.SCAN_UNROLL
        def rt(wn, level_temp, ext, w0, cosbar):
            return K.two_stream_upflux(wn, level_temp, ext, w0, cosbar)
        return jax.jit(rt)

    def make_whole(rt="xla"):
        def whole(ch, p):
            wn, LL, CIA, rb1, rb2, rbf = ch
            return K.chunk_spectrum(wn, LL, CIA, rb1, rb2, rbf, p, h2m,
                                    False, False, do_bff, rt)
        return jax.jit(whole)

    # RT inputs per chunk and patch, built as in chunk_spectrum
    rt_in = []
    for ch in jb._chunks:
        wn, LL, CIA, rb1, rb2, rbf = ch
        gas = lines_fn(LL, p) + cia_fn(CIA, p) + rayl_fn(wn, p)
        if do_bff:
            gas = gas + hmbff_fn(wn, p)
        rayl = rayl_fn(wn, p)
        cext, cscat, cgg = cloud_fn(rb1, rb2, rbf, p)
        for ip in range(cext.shape[0]):
            ext = cext[ip] + gas
            w0 = (cscat[ip] + rayl) / ext
            cosbar = jnp.where(p["cloudy"][ip], cgg[ip], 0.0)
            rt_in.append(sync((wn, p["level_temp"], ext, w0, cosbar)))

    def over_chunks(f):
        return lambda: sync([f(ch) for ch in jb._chunks])

    res = {}
    res["host prep"] = _median_time(lambda: sync(jb._prepare(state)[0]), a.repeat)
    res["lines"] = _median_time(over_chunks(lambda ch: lines_fn(ch[1], p)), a.repeat)
    res["cia"] = _median_time(over_chunks(lambda ch: cia_fn(ch[2], p)), a.repeat)
    res["rayleigh"] = _median_time(over_chunks(lambda ch: rayl_fn(ch[0], p)), a.repeat)
    if do_bff:
        res["hmbff"] = _median_time(over_chunks(lambda ch: hmbff_fn(ch[0], p)), a.repeat)
    res["clouds"] = _median_time(over_chunks(lambda ch: cloud_fn(*ch[3:], p)), a.repeat)

    default_unroll = K.SCAN_UNROLL
    rt_times, whole_times, cs_times, ref = {}, {}, {}, None
    for u in a.unroll:
        K.SCAN_UNROLL = u
        rt = make_rt()
        rt_times[u] = _median_time(lambda: sync([rt(*x) for x in rt_in]), a.repeat)
        whole = make_whole()
        whole_times[u] = _median_time(over_chunks(lambda ch: whole(ch, p)), a.repeat)
        jb2 = JaxBackend(data, chunk_size=a.chunk, rt="xla")   # compiles with this unroll
        flux = jb2.compute_spectrum(state).flux
        cs_times[u] = _median_time(lambda: jb2.compute_spectrum(state), a.repeat)
        if ref is None:
            ref = flux
        diff = float(np.max(np.abs(flux / ref - 1)))
        if diff > 1e-12:
            raise RuntimeError(f"unroll={u} changes the spectrum by {diff:.1e}")
        del jb2
    K.SCAN_UNROLL = default_unroll

    # ---- the single-kernel (Pallas) RT ----
    pallas = {}
    if not a.no_pallas:
        from forward_model.backends import jax_rt_pallas as P
        interp = dev.platform != "gpu"
        for blk in a.blocks:
            try:
                f = jax.jit(lambda *x, blk=blk: P.two_stream_upflux(
                    *x, interpret=interp, block=blk))
                pallas[f"RT block={blk}"] = _median_time(
                    lambda: sync([f(*x) for x in rt_in]), a.repeat)
            except Exception as exc:
                print(f"Pallas RT, block {blk}: FAILED  {type(exc).__name__}: {exc}")
        if pallas:
            rt_mode = "pallas_interpret" if interp else "pallas"
            whole = make_whole(rt_mode)
            pallas["whole chunk"] = _median_time(over_chunks(lambda ch: whole(ch, p)), a.repeat)
            jp = JaxBackend(data, chunk_size=a.chunk, rt=rt_mode)
            flux = jp.compute_spectrum(state).flux
            pallas["compute_spectrum"] = _median_time(lambda: jp.compute_spectrum(state), a.repeat)
            pallas_diff = float(np.max(np.abs(flux / ref - 1)))
            del jp

    u0 = a.unroll[0]
    nl, ng, C = a.nlayers, a.ngas, jb.chunk_size
    line_bytes = 3 * nl * ng * C * 4 * jb.nchunk
    print(f"{'stage':22s} {'ms/call':>9s}")
    for k, v in res.items():
        extra = ""
        if k == "lines":
            extra = f"   ({line_bytes / v / 1e9:.0f} GB/s of line-list gathers)"
        print(f"{k:22s} {1e3 * v:9.2f}{extra}")
    print(f"{'RT (unroll=%d)' % u0:22s} {1e3 * rt_times[u0]:9.2f}")
    sep = sum(v for k, v in res.items() if k != "host prep") + rt_times[u0]
    print(f"{'sum of device stages':22s} {1e3 * sep:9.2f}")
    print(f"\n{'unroll':>6s} {'RT':>9s} {'whole chunk':>12s} {'compute_spectrum':>17s}   (ms/call)")
    for u in a.unroll:
        print(f"{u:6d} {1e3 * rt_times[u]:9.2f} {1e3 * whole_times[u]:12.2f} "
              f"{1e3 * cs_times[u]:17.2f}")

    if pallas:
        print(f"\nPallas single-kernel RT (block = wavenumbers per program), ms/call:")
        for k, v in pallas.items():
            print(f"  {k:20s} {1e3 * v:9.2f}")
        print(f"  spectrum vs XLA RT: max rel diff {pallas_diff:.1e}")

    if a.trace:
        K.SCAN_UNROLL = default_unroll
        jt = JaxBackend(data, chunk_size=a.chunk)   # default RT for this device
        jt.compute_spectrum(state)
        with jax.profiler.trace(a.trace):
            for _ in range(3):
                jt.compute_spectrum(state)
        print(f"\nwrote JAX profiler trace to {a.trace}/")

    if a.json:
        out = dict(vars(a), nwave=int(data.nwave), nchunk=jb.nchunk, chunk_len=jb.chunk_size,
                   host=platform.node(), jax_device=f"{dev.platform}:{dev.device_kind}",
                   stages_s=res, rt_s={str(k): v for k, v in rt_times.items()},
                   whole_chunk_s={str(k): v for k, v in whole_times.items()},
                   compute_spectrum_s={str(k): v for k, v in cs_times.items()},
                   pallas_s=pallas, pallas_max_rel_diff=pallas_diff if pallas else None)
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
