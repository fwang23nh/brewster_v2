#!/usr/bin/env python
"""Time the forward-model backends against each other on a synthetic case.

Builds a synthetic case of the requested size (no Linelists/ or Clouds/
needed), runs the Fortran backend and the JAX backend (on whatever device JAX
picks: GPU if available), checks they agree, and reports per-call times for
a sweep of JAX chunk sizes.

    # quick check on a laptop
    python -m benchmarks.profile_backends --R 10000 --w1 1 --w2 15

    # target case on an A100
    python -m benchmarks.profile_backends --R 100000 --w1 3 --w2 18 \\
        --ngas 10 --case mie_lognormal --chunks 4096 8192 16384 32768 \\
        --json r100k_gpu.json

Use --skip-fortran to time only JAX (the Fortran takes ~10 s per call at
R100k over 3-18 um).
"""

import argparse
import json
import platform
import time

import numpy as np

from tests.forward_model import cases


def _time(fn, repeat):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="mie_lognormal", choices=cases.CASE_NAMES)
    ap.add_argument("--R", type=float, default=10000.0)
    ap.add_argument("--w1", type=float, default=1.0)
    ap.add_argument("--w2", type=float, default=15.0)
    ap.add_argument("--ngas", type=int, default=cases.DEFAULT_NGAS)
    ap.add_argument("--nlayers", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--chunks", type=int, nargs="*", default=[None],
                    help="target chunk sizes to try (0 = whole grid; default: platform default)")
    ap.add_argument("--gnostics", type=int, default=0, choices=(0, 1))
    ap.add_argument("--skip-fortran", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)

    import jax
    from forward_model import backends
    from forward_model.backends.jax_backend import JaxBackend, default_chunk_size

    inp = cases.build_case(a.case, R=a.R, w1=a.w1, w2=a.w2,
                           nlayers=a.nlayers, ngas=a.ngas)
    data, state = cases.to_backend_inputs(inp)
    dev = jax.devices()[0]
    print(f"case={a.case} R={a.R:g} {a.w1}-{a.w2} um nwave={data.nwave} "
          f"ngas={a.ngas} linelist={data.linelist.nbytes / 1e9:.2f} GB")
    print(f"JAX {jax.__version__} on {dev.platform}: {dev.device_kind}")
    result = dict(vars(a), nwave=data.nwave, host=platform.node(),
                  jax_device=f"{dev.platform}:{dev.device_kind}", jax={})

    ref = None
    if not a.skip_fortran:
        fb = backends.create_backend("fortran", data)
        ref = fb.compute_spectrum(state, a.gnostics).flux
        tf, _ = _time(lambda: fb.compute_spectrum(state, a.gnostics), a.repeat)
        result["fortran_s"] = tf
        print(f"fortran            {tf:8.3f} s/call")
        del fb

    for C in a.chunks:
        C = default_chunk_size() if C is None else C
        t0 = time.perf_counter()
        jb = JaxBackend(data, chunk_size=C)
        t_init = time.perf_counter() - t0
        t0 = time.perf_counter()
        flux = jb.compute_spectrum(state, a.gnostics).flux
        t_first = time.perf_counter() - t0
        tj, _ = _time(lambda: jb.compute_spectrum(state, a.gnostics), a.repeat)
        line = (f"jax chunk={C:<7d} [{jb.nchunk} x {jb.chunk_size}] {tj:8.3f} s/call  "
                f"(setup {t_init:.1f} s, first call incl. compile {t_first:.1f} s)")
        entry = dict(s_per_call=tj, setup_s=t_init, first_call_s=t_first,
                     nchunk=jb.nchunk, chunk_len=jb.chunk_size)
        if ref is not None:
            err = float(np.max(np.abs(flux / ref - 1)))
            line += f"  max rel diff vs fortran {err:.1e}"
            entry["max_rel_diff"] = err
            if "fortran_s" in result:
                line += f"  speedup x{result['fortran_s'] / tj:.1f}"
        print(line, flush=True)
        result["jax"][str(C)] = entry
        del jb

    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
