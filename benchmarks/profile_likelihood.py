#!/usr/bin/env python
"""Time the whole likelihood (test_module.lnlike) and where the time goes.

Sets up a realistic retrieval, modelled on the check_brewster L dwarf case:
10 gases, Hansen Mie slab + deck clouds, H- bff, PT type 2, an R-file
instrument with three tolerance/scale regions. It then times repeated
``lnlike`` calls, split into:

  modelspec (python)   set-up in test_module.modelspec (T-P profile,
                       abundances, cloud profiles, ...)
  forward model        the backend's compute_spectrum
  proc_spec            shifting + instrumental convolution onto the data grid
  rest of lnlike       likelihood arithmetic etc.

By default the line lists and Mie tables are synthetic (same shapes as real
ones; timings don't depend on the values), so it runs anywhere at any
resolution. Give --xpath/--xlist/--cloudpath to use real files instead.

    python -m benchmarks.profile_likelihood --backend jax --R 100000 --w1 3 --w2 18
    python -m benchmarks.profile_likelihood --backend fortran --R 10000 --w1 1 --w2 15 --ncalls 5
    python -m benchmarks.profile_likelihood --backend jax --cprofile   # function-level detail

The observed spectrum is synthetic: resolving power --obs-R sampled at
--obs-sampling pixels per resolution element (JWST-like defaults).
"""

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import tempfile
import time
from collections import namedtuple

import numpy as np

from tests.forward_model import cases

GASLIST = ['h2o', 'co', 'co2', 'ch4', 'tio', 'vo', 'crh', 'feh', 'k', 'na']
MOLMASS = dict(h2o=18.01528, co=28.0104, co2=44.0, ch4=16.04276, tio=63.8794,
               vo=66.9409, crh=53.00404, feh=56.85, k=39.0983, na=22.98977)

# check_brewster L dwarf parameters (2M2224 with Mie clouds), in dictionary order
THETA = dict(
    h2o=-3.55278369, co=-2.83012757, co2=-4.31062021, ch4=-4.95190596,
    tio=-9.77059307, vo=-8.85409603, crh=-8.4153943, feh=-7.85745521,
    K_Na=-6.5725089, logg=5.46814691, r2d2=2.68655361e-20,
    dlambda=0.00283604013, scale1=1.07209671, scale2=1.11922607,
    tolerance_parameter_1=-31.6119701, tolerance_parameter_2=-33.2775232,
    tolerance_parameter_3=-34.6762823, alpha1=0.345025551, alpha2=0.0678307874,
    logP1=0.0756891116, logP3=1.71616709, T3=4886.46433,
    tau_mcs_MgSiO3Cry=5.42024548, logp_mcs_MgSiO3Cry=-2.76574938 + 0.438059949,
    dp_mcs_MgSiO3Cry=0.438059949, hansen_a_mcs_MgSiO3Cry=-0.573919866,
    hansen_b_mcs_MgSiO3Cry=0.0858329576, logp_mcd_Fe2O3_WS15=0.872374998,
    dp_mcd_Fe2O3_WS15=4.3939299, hansen_a_mcd_Fe2O3_WS15=-1.96757779,
    hansen_b_mcd_Fe2O3_WS15=0.0624967679,
)


def synthetic_observation(w1, w2, obs_R, sampling, tmpdir):
    """Observed wavelength grid and a 3-region R-file (tolerance/scale flags
    (1,0), (2,1), (3,2), as in the check_brewster R-file)."""
    lo, hi = w1 * 1.01, w2 * 0.99
    step = 1.0 / (obs_R * sampling)
    wl = lo * np.exp(np.arange(int(np.log(hi / lo) / step)) * step)
    third = np.array_split(np.arange(wl.size), 3)
    tol = np.empty(wl.size)
    scl = np.empty(wl.size)
    for k, idx in enumerate(third):
        tol[idx], scl[idx] = k + 1, k
    rfile = os.path.join(tmpdir, "synthetic_R_file.txt")
    np.savetxt(rfile, np.column_stack([np.full(wl.size, obs_R), wl, tol, scl]))
    obspec = np.asfortranarray(np.vstack([wl, np.full(wl.size, 1e-15),
                                          np.full(wl.size, 1e-17)]))
    return obspec, rfile


def install_synthetic_opacities(utils, R, w1, w2):
    """Replace the line-list and Mie readers used by ArgsGen."""
    wavenum = cases.wavenumber_grid(w1, w2, R)

    def get_gasdetails(gaslist, w1_, w2_, xpath=None, xlist=None):
        gasnames = utils.fortran_gasnames(gaslist)
        gasmass = np.asfortranarray([MOLMASS.get(g.lower(), 20.0) for g in gaslist],
                                    dtype='float32')
        return cases.line_temps(), wavenum.copy(), gasnames, gasmass, wavenum.size

    data, miewave, mierad = cases.synthetic_mie(1, nrad=60)

    def get_clouddata(name, cloudpath=None):
        return [data[0, 0], data[0, 1], data[0, 2]], miewave, mierad

    utils.get_gasdetails = get_gasdetails
    utils.get_clouddata = get_clouddata
    return wavenum


def build_run(a, tmpdir):
    """Retrieval set-up as in code_test.MieClouds_Ldwarf; returns (re_params, theta)."""
    import settings
    import utils

    synthetic = a.xpath is None
    if synthetic:
        install_synthetic_opacities(utils, a.R, a.w1, a.w2)
    obspec, rfile = synthetic_observation(a.w1, a.w2, a.obs_R, a.obs_sampling, tmpdir)
    instrument = utils.Instrument(wavelength_range=[a.w1, a.w2], R_file=rfile, obspec=obspec)
    re_params = utils.Retrieval_params(
        samplemode='mcmc', chemeq=getattr(a, 'chemeq', 0), gaslist=GASLIST, gastype_list=['U'] * len(GASLIST),
        do_fudge=1, ptype=2, do_clouds=1, npatches=1,
        cloud_name=['MgSiO3Cry.mieff', 'Fe2O3_WS15.mieff'], cloud_type=['slab', 'deck'],
        cloudpatch_index=[[1], [1]], particle_dis=['hansen', 'hansen'],
        instrument=instrument, vrad=False, vsini=False, fwhm=None,
        num_coarsePress=None, num_finePress=None)
    model = utils.ModelConfig('mcmc', 1, cloudpath=a.cloudpath or "synthetic/",
                              backend=a.backend)
    model.do_bff = 1
    model.malk = 0
    model.xlist = a.xlist or "synthetic"
    model.xpath = a.xpath or "synthetic/"
    model.dist = 11.35
    model.update_dictionary()
    args = utils.ArgsGen(re_params, model, instrument, obspec)
    settings.init(args)
    settings.cia = args.cia
    if synthetic:
        settings.linelist = cases.synthetic_linelist(args.inwavenum, args.press,
                                                     args.inlinetemps, len(args.gaslist))
    else:
        settings.linelist = utils.get_opacities(args.gaslist, args.w1, args.w2, args.press,
                                                args.xpath, args.xlist, args.malk)
    settings.cloudata = args.cloudata
    all_params, _ = utils.get_all_parametres(re_params.dictionary)
    values = dict(THETA)
    if re_params.chemeq == 1:
        values.update(mh=0.0, co=1.0)   # [M/H] and C/O replace the gas VMRs
    missing = [p for p in all_params if p not in values]
    if missing:
        raise RuntimeError(f"no test value for parameters {missing}")
    theta = [values[p] for p in all_params]
    return re_params, theta, args


class Timer:
    def __init__(self):
        self.t = {}

    def wrap(self, key, fn):
        def wrapped(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.t.setdefault(key, []).append(time.perf_counter() - t0)
        return wrapped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="jax", choices=("fortran", "jax"))
    ap.add_argument("--R", type=float, default=100000.0, help="model resolving power")
    ap.add_argument("--w1", type=float, default=3.0)
    ap.add_argument("--w2", type=float, default=18.0)
    ap.add_argument("--obs-R", dest="obs_R", type=float, default=2700.0)
    ap.add_argument("--obs-sampling", dest="obs_sampling", type=float, default=2.0)
    ap.add_argument("--ncalls", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=None,
                    help="JAX chunk size (sets BREWSTER_JAX_CHUNK; 0 = whole grid)")
    ap.add_argument("--cprofile", action="store_true", help="also print a cProfile of 3 calls")
    ap.add_argument("--xpath", help="use real line lists from here (with --xlist)")
    ap.add_argument("--xlist")
    ap.add_argument("--cloudpath", help="real Mie files (needed with --xpath)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.chunk is not None:
        os.environ["BREWSTER_JAX_CHUNK"] = str(a.chunk)

    import test_module
    import specops  # noqa: F401
    from forward_model import backends

    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        re_params, theta, args = build_run(a, tmpdir)
        t_setup = time.perf_counter() - t0
    print(f"backend={a.backend} model R={a.R:g} {a.w1}-{a.w2} um nwave={args.inwavenum.size} "
          f"ngas={len(args.gaslist)} | data: R={a.obs_R:g}, {args.obspec.shape[1]} points | "
          f"{'synthetic' if a.xpath is None else 'real'} opacities (set-up {t_setup:.1f} s)")

    timer = Timer()
    test_module.modelspec = timer.wrap("modelspec", test_module.modelspec)
    test_module.proc_spec = timer.wrap("proc_spec", test_module.proc_spec)

    # first call: builds the backend (copies tables to the GPU) and compiles
    t0 = time.perf_counter()
    first = test_module.lnlike(theta, re_params)
    t_first = time.perf_counter() - t0
    fm = backends.backend_for(args)
    fm.compute_spectrum = timer.wrap("forward", fm.compute_spectrum)
    timer.t.clear()
    print(f"first call (backend set-up + compile): {t_first:.2f} s   lnlike = {first:.6g}"
          + (f"   RT: {fm.rt}" if hasattr(fm, "rt") else ""))

    totals = []
    for _ in range(a.ncalls):
        t0 = time.perf_counter()
        test_module.lnlike(theta, re_params)
        totals.append(time.perf_counter() - t0)

    med = {k: float(np.median(v)) for k, v in timer.t.items()}
    tot = float(np.median(totals))
    parts = {
        "modelspec (python)": med["modelspec"] - med["forward"],
        "forward model": med["forward"],
        "proc_spec": med["proc_spec"],
        "rest of lnlike": tot - med["modelspec"] - med["proc_spec"],
    }
    print(f"\nmedian of {a.ncalls} lnlike calls (wall-clock seconds)")
    for k, v in parts.items():
        print(f"  {k:20s} {v:9.4f}  {100 * v / tot:5.1f}%")
    print(f"  {'total':20s} {tot:9.4f}   ({1 / tot:.1f} likelihoods/s)")

    if a.cprofile:
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(3):
            test_module.lnlike(theta, re_params)
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
        print("\ncProfile, 3 calls, sorted by cumulative time:\n" + s.getvalue())

    if a.json:
        out = dict(vars(a), nwave=int(args.inwavenum.size), nobs=int(args.obspec.shape[1]),
                   host=platform.node(), first_call_s=t_first, total_s=tot,
                   parts=parts, all_totals=totals)
        if a.backend == "jax":
            import jax
            d = jax.devices()[0]
            out["jax_device"] = f"{d.platform}:{d.device_kind}"
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
