#!/usr/bin/env python
"""Likelihood throughput with several MPI ranks sharing one GPU.

--setup w0415 times the real W0415 R30K retrieval likelihood (fixed FWHM,
vrad, vsini, KCl slab; synthetic opacities; needs W0415_G395H_spectrum.dat in
the working directory) as emcee calls it (test_module.lnprob). Rank 0 also
prints the median time of the main steps of a call.

Each rank sets up the same retrieval as benchmarks/profile_likelihood.py
(its own copy of the line list on the GPU), warms up, then all ranks call
``lnlike`` for the same fixed wall-clock window. Rank 0 reports the total
likelihoods per second. Compare 1, 2, 3, ... ranks on one GPU:

    mpirun -np 1 python -m benchmarks.throughput_ranks --R 100000 --w1 3 --w2 18
    mpirun -np 3 python -m benchmarks.throughput_ranks --R 100000 --w1 3 --w2 18

JAX normally reserves 75% of the GPU memory when it starts, so a second
process would fail. This script turns that off
(XLA_PYTHON_CLIENT_PREALLOCATE=false) unless it is already set.
"""

import argparse
import json
import os
import platform
import tempfile
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="jax", choices=("fortran", "jax"))
    ap.add_argument("--R", type=float, default=100000.0)
    ap.add_argument("--w1", type=float, default=3.0)
    ap.add_argument("--w2", type=float, default=18.0)
    ap.add_argument("--obs-R", dest="obs_R", type=float, default=2700.0)
    ap.add_argument("--obs-sampling", dest="obs_sampling", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=30.0, help="length of the timed window")
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--setup", default="lnlike", choices=("lnlike", "w0415"),
                    help="lnlike: the profile_likelihood set-up (R-file, no vsini), timing "
                         "test_module.lnlike; w0415: the W0415 R30K retrieval set-up "
                         "(W0415_R30K_GPU.setup: fixed FWHM, vrad, vsini, KCl slab) with "
                         "synthetic opacities, timing test_module.lnprob as emcee calls it")
    ap.add_argument("--config", default="fwhm", choices=("fwhm", "rfile", "rfile_mh"),
                    help="W0415_R30K_GPU configuration for --setup w0415")
    ap.add_argument("--thetas", help="--setup w0415: .npy of parameter vectors (e.g. "
                    "posterior walkers) to cycle through instead of one starting walker")
    ap.add_argument("--fixed-scale", dest="fixed_scale", action="store_true",
                    help="set resolution_scale to 1 in every theta")
    ap.add_argument("--no-pixel", dest="no_pixel", action="store_true",
                    help="turn the post-pixelized LSF off")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    a.xpath = a.xlist = a.cloudpath = None
    if a.chunk is not None:
        os.environ["BREWSTER_JAX_CHUNK"] = str(a.chunk)

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    import numpy as np
    import test_module
    import specops

    thetas = None
    if a.setup == "w0415":
        re_params, theta, args = build_w0415(a)
        call = test_module.lnprob
        if a.no_pixel:
            args.pixelized_lsf = False
        if a.thetas:
            import utils
            names = utils.get_all_parametres(re_params.dictionary)[0]
            thetas = np.load(a.thetas)
            if thetas.ndim != 2 or thetas.shape[1] != len(names):
                raise ValueError(f"{a.thetas}: shape {thetas.shape}, need (n, {len(names)})")
            if a.fixed_scale and "resolution_scale" in names:
                thetas[:, names.index("resolution_scale")] = 1.0
            theta = thetas[0]
    else:
        from benchmarks.profile_likelihood import build_run
        with tempfile.TemporaryDirectory() as tmpdir:
            re_params, theta, args = build_run(a, tmpdir)
        call = test_module.lnlike
    t0 = time.perf_counter()
    for _ in range(3):                      # backend set-up, compile, warm up
        lnl = call(theta, re_params)
    if thetas is not None:                  # compile every shape the walkers need
        for th in thetas[:: max(1, len(thetas) // 20)]:
            call(th, re_params)
    t_warm = time.perf_counter() - t0

    # time the main steps of each call (median per rank)
    from forward_model import backends
    steps = {}

    def timed(key, fn):
        def wrapped(*x, **k):
            t = time.perf_counter()
            try:
                return fn(*x, **k)
            finally:
                steps.setdefault(key, []).append(time.perf_counter() - t)
        return wrapped
    fm = backends.backend_for(args)
    fm.compute_spectrum = timed("forward model", fm.compute_spectrum)
    test_module.modelspec = timed("modelspec (incl. forward)", test_module.modelspec)
    test_module.proc_spec = timed("proc_spec", test_module.proc_spec)
    test_module.lnlike = timed("lnlike", test_module.lnlike)
    rot = specops._rot_broad
    specops._rot_broad = lambda args_instance: timed("rotational broadening", rot(args_instance))
    specops.prism_non_uniform = timed("FWHM convolution (Fortran)", specops.prism_non_uniform)
    conv = specops._conv_R
    specops._conv_R = lambda args_instance: timed("R convolution (per region)", conv(args_instance))
    if a.setup != "w0415":
        call = test_module.lnlike

    comm.Barrier()
    start = time.perf_counter()
    n = 0
    busy = []
    while time.perf_counter() - start < a.seconds:
        t1 = time.perf_counter()
        th = theta if thetas is None else thetas[(rank + n * size) % len(thetas)]
        call(th, re_params)
        busy.append(time.perf_counter() - t1)
        n += 1
    elapsed = time.perf_counter() - start
    comm.Barrier()

    parts = {k: float(np.median(v)) for k, v in steps.items()}
    per_rank = comm.gather(dict(rank=rank, calls=n, elapsed=elapsed, lnlike=float(lnl),
                                warmup_s=t_warm, median_call_s=sorted(busy)[len(busy) // 2],
                                parts_s=parts),
                           root=0)
    if rank == 0:
        total = sum(r["calls"] / r["elapsed"] for r in per_rank)
        dev = ""
        if a.backend == "jax":
            import jax
            d = jax.devices()[0]
            dev = f"{d.platform}:{d.device_kind}"
        from forward_model import backends
        rt = getattr(backends.backend_for(args), "rt", "-")
        what = (f"W0415 R30K retrieval set-up (lnprob), config {a.config}"
                f"{', thetas ' + a.thetas if a.thetas else ''}"
                f"{', resolution_scale = 1' if a.fixed_scale else ''}"
                f"{', no pixelization' if a.no_pixel else ''}" if a.setup == "w0415"
                else f"R={a.R:g} {a.w1}-{a.w2} um")
        print(f"backend={a.backend} (RT: {rt}) {what}, {size} rank(s) on {dev or 'CPU'}")
        for r in per_rank:
            print(f"  rank {r['rank']}: {r['calls']} calls in {r['elapsed']:.1f} s, "
                  f"median {1e3 * r['median_call_s']:.1f} ms/call, lnlike {r['lnlike']:.6g}")
        print(f"total: {total:.1f} likelihoods/s")
        keys = per_rank[0]["parts_s"].keys()
        if keys:
            print("median time per call, averaged over ranks (ms):")
            for k in keys:
                print(f"  {k:30s} {1e3 * np.mean([r['parts_s'][k] for r in per_rank]):8.2f}")
        if a.json:
            with open(a.json, "w") as f:
                json.dump(dict(vars(a), ranks=size, host=platform.node(), device=dev,
                               likelihoods_per_s=total, per_rank=per_rank), f, indent=2)
            print(f"wrote {a.json}")


def build_w0415(a):
    """The W0415 R30K retrieval set-up with synthetic opacities and Mie data,
    and a starting walker as emcee would draw it (same on every rank)."""
    import numpy as np
    import retrieval_run
    import settings
    import utils
    import W0415_R30K_GPU as run
    from benchmarks.profile_likelihood import install_synthetic_opacities
    from tests.forward_model import cases

    install_synthetic_opacities(utils, 30000.0, *run.WAVELENGTH_RANGE)
    re_params, model, io, inst, obspec = run.setup(
        xpath="synthetic/", cloudpath="synthetic/", outdir="/tmp/", backend=a.backend,
        config=a.config)
    args = utils.ArgsGen(re_params, model, inst, obspec)
    settings.init(args)
    settings.cia = args.cia
    settings.linelist = cases.synthetic_linelist(args.inwavenum, args.press, args.inlinetemps,
                                                 len(args.gaslist))
    settings.cloudata = args.cloudata
    all_params, _ = utils.get_all_parametres(re_params.dictionary)
    model.ndim = len(all_params)
    model.nwalkers = 16 * model.ndim
    r2d2 = (71492e3)**2. / (model.dist * 3.086e+16)**2.
    d = re_params.dictionary['refinement_params']['params']
    d['r2d2']['MC_init_dis'] = ['normal', r2d2, 0.1 * r2d2]
    for p in all_params:
        if p.startswith('tolerance_parameter'):
            d[p]['MC_init_dis'] = ['customized',
                                   retrieval_run.tolerance_parameter_customized_distribution]
    np.random.seed(0)
    theta = utils.MC_P0_gen(re_params.dictionary, model, args)[0]
    return re_params, theta, args


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # one rank failing (e.g. out of GPU memory) must not leave the others
        # waiting at a barrier until the job's time limit
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
