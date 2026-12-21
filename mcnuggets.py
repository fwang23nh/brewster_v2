#!/usr/bin/env python
"""McNuggets: post-processing of a Brewster emcee retrieval.

For posterior draws from the end of the chain, recompute the model spectrum
over a wide wavelength range (default 0.7-20 um), add a Planck tail
for the flux beyond its red end (at the resulting Teff, matched to the
mean flux over the last 0.5 um), and append log10(Lbol/Lsun),
Teff (K), radius (R_Jup) and mass (M_Jup) to each draw. The result is
written to <outdir>/<runname>_postprod.pk1: a numpy array with one row per
draw, the retrieval's parameters followed by those four columns
(nugbits.DERIVED).

The run is found from its driver file, which is read but not run:

    mpirun python mcnuggets.py W0146_P7_NC.py
    mpirun python mcnuggets.py W0146_P7_NC.py --backend jax     # on a GPU node

or directly with --runname NAME --outdir DIR. Everything else comes from
the run's own files in outdir: <runname>_runargs.pic, _configs.pic,
_cloudata.pic (cloudy runs) and the chain (<runname>.pk1 when the run has
finished, otherwise _snapshot.pic).

The line lists must cover the requested wavelength range; the opacity
files and list of the retrieval are used unless --xpath / --xlist are given.
Each MPI rank computes its share of the draws; the line list is held once
per node in shared memory.
"""
import argparse
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI

import nugbits as nb
import settings
import utils
from forward_model.build import ciamod

__author__ = "Ben Burningham, Fei Wang"
__license__ = "GPL"
__status__ = "Development"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("driver", nargs="?", help="the retrieval's driver file (.py)")
    ap.add_argument("--runname", help="instead of / overriding the driver file")
    ap.add_argument("--outdir", help="instead of / overriding the driver file")
    ap.add_argument("--fin", default="auto", choices=("auto", "0", "1"),
                    help="1: finished sampler (<runname>.pk1); 0: latest snapshot; "
                         "auto (default): the sampler if it exists")
    ap.add_argument("--nsamples", type=int, default=100000,
                    help="posterior draws to process (default 100000)")
    ap.add_argument("--last", type=int, default=2000,
                    help="draw from the last N iterations (default 2000)")
    ap.add_argument("--w1", type=float, default=0.7, help="micron (default 0.7)")
    ap.add_argument("--w2", type=float, default=20.0, help="micron (default 20)")
    ap.add_argument("--tail-window", dest="tail_window", type=float, default=0.5,
                    help="micron at the red end used to scale the Planck tail "
                         "(default 0.5)")
    ap.add_argument("--no-tail", dest="no_tail", action="store_true",
                    help="no Planck tail beyond w2 (as V1)")
    ap.add_argument("--sigphot", type=float, default=0.02,
                    help="flux calibration uncertainty, mag (default 0.02)")
    ap.add_argument("--sigdist", type=float, default=None,
                    help="distance uncertainty, pc (default: the run's dist_err)")
    ap.add_argument("--dist", type=float, default=None,
                    help="replace the run's distance, pc (e.g. a new parallax)")
    ap.add_argument("--backend", default="fortran", choices=("fortran", "jax"),
                    help="forward model (default fortran; jax on a GPU node)")
    ap.add_argument("--xpath", help="line-list directory (default: the run's)")
    ap.add_argument("--xlist", help="gas list file (default: the run's)")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed for the draws and the distance/calibration noise")
    ap.add_argument("--test", type=int, default=0, metavar="N",
                    help="only process N draws, written to <runname>_postprod_test.pk1")
    ap.add_argument("--out", help="output file (default <outdir>/<runname>_postprod.pk1)")
    a = ap.parse_args(argv)
    if a.driver is None and not (a.runname and a.outdir):
        ap.error("give a driver file, or --runname and --outdir")
    if not 0 < a.w1 < a.w2:
        ap.error("need 0 < w1 < w2")
    if a.tail_window <= 0:
        ap.error("--tail-window must be > 0")
    if a.sigphot < 0 or (a.sigdist is not None and a.sigdist < 0):
        ap.error("uncertainties must be >= 0")
    return a


def split(container, count):
    return [container[i::count] for i in range(count)]


def log(*msg):
    print(*msg, flush=True)


def main(argv=None):
    a = parse_args(argv)
    t_begin = time.perf_counter()
    world = MPI.COMM_WORLD
    node = world.Split_type(MPI.COMM_TYPE_SHARED)
    rank = node.Get_rank()
    root = world.rank == 0
    source_dir = Path(__file__).resolve().parent

    run = nb.read_driver(a.driver) if a.driver else {}
    runname = a.runname or run["runname"]
    outdir = a.outdir or run["outdir"]
    prefix = nb.run_prefix(outdir, runname)
    args_instance, re_params, configs = nb.load_run(prefix)
    if re_params.samplemode != "mcmc":
        raise ValueError("mcnuggets reads emcee chains (samplemode 'mcmc')")

    # the wide wavelength range, and the model on it
    w1, w2 = a.w1, a.w2
    args_instance.w1, args_instance.w2 = w1, w2
    if a.dist is not None:
        args_instance.dist = a.dist
    sigdist = a.sigdist if a.sigdist is not None else float(getattr(args_instance, "dist_err", 0.0))
    if hasattr(args_instance, "backend") or a.backend != "fortran":
        args_instance.backend = a.backend
    xpath = Path(a.xpath or args_instance.xpath)
    if not xpath.is_absolute():
        xpath = source_dir / xpath
    args_instance.xpath = str(xpath) + os.sep
    xlist = Path(a.xlist or args_instance.xlist)
    if not xlist.is_absolute():
        xlist = source_dir / xlist
    args_instance.xlist = str(xlist)

    details = None
    if rank == 0:
        details = utils.get_gasdetails(args_instance.gaslist, w1, w2,
                                       args_instance.xpath, args_instance.xlist)
    (args_instance.inlinetemps, args_instance.inwavenum, args_instance.gasnames,
     args_instance.gasmass, nwave) = node.bcast(details, root=0)
    args_instance.nwave = nwave
    args_instance.inwavenum = np.asfortranarray(args_instance.inwavenum, dtype="float64")
    wl = 1e4 / args_instance.inwavenum
    if nwave < 2 or wl.min() > w1 * 1.01 or wl.max() < w2 * 0.99:
        raise ValueError(f"the line lists ({args_instance.xlist}) only cover "
                         f"{wl.min():.3f}-{wl.max():.3f} um of the requested {w1}-{w2} um: "
                         "use --w1/--w2 inside their range, or --xpath/--xlist")

    cia_file = source_dir / "data" / "CIA_DS_aug_2015.dat"
    with cia_file.open() as f:
        for _ in range(3):
            next(f)
        args_instance.nciawave, args_instance.nciatemps = map(int, next(f).split())
    args_instance.ciatemps = np.zeros(args_instance.nciatemps, dtype="float32", order="F")
    settings.init(args_instance)
    settings.cia, cia_win = utils.shared_memory_array(
        rank, node, (4, args_instance.nciatemps, nwave), datatype="f")
    cia_win.Lock_all()
    if rank == 0:
        ciamod.read_cia(str(cia_file), args_instance.nciawave, args_instance.inwavenum,
                        settings.cia, args_instance.ciatemps)
    args_instance.ciatemps = node.bcast(args_instance.ciatemps, root=0)

    ngas = len(args_instance.gaslist)
    shape = (ngas, args_instance.press.size, args_instance.inlinetemps.size, nwave)
    if root:
        log(f"{runname}: model {w1}-{w2} um, {nwave} wavelengths, {ngas} gases; "
            f"line list {np.prod(shape) * 4 / 1e9:.1f} GB per node; backend {a.backend}; "
            f"{world.size} ranks")
    settings.linelist, line_win = utils.shared_memory_array(rank, node, shape, datatype="f")
    line_win.Lock_all()
    if rank == 0:
        settings.linelist[:, :, :, :] = utils.get_opacities(
            args_instance.gaslist, w1, w2, args_instance.press,
            args_instance.xpath, args_instance.xlist, args_instance.malk)
    windows = [cia_win, line_win]
    if re_params.dictionary.get("cloud"):
        cloud_shape = (len(args_instance.cloudname_set), 3,
                       args_instance.miewave.size, args_instance.mierad.size)
        settings.cloudata, cloud_win = utils.shared_memory_array(rank, node, cloud_shape)
        cloud_win.Lock_all()
        windows.append(cloud_win)
        if rank == 0:
            settings.cloudata[:, :, :, :] = utils.pickle_load(prefix + "_cloudata.pic")
    else:
        settings.cloudata = np.zeros((0, 0), dtype=float)
    for win in windows:
        win.Sync()
    node.Barrier()
    for win in windows:
        win.Sync()

    # the draws: read on the world root, scattered with their row numbers
    jobs = None
    if root:
        nsamp = a.test if a.test > 0 else a.nsamples
        samples, lnprob, info = nb.get_samples(prefix, a.fin, nsamp, a.last, a.seed)
        log(f"{nsamp} draws from iterations {info['start'] + 1}-{info['niter']} of "
            f"{info['source']} ({info['pool']} samples from {info['nwalkers']} walkers"
            f"{', with replacement' if info['replace'] else ''}); distance "
            f"{args_instance.dist} +- {sigdist} pc, calibration +- {a.sigphot} mag")
        jobs = split(list(enumerate(samples)), world.size)
        t0 = time.perf_counter()
    jobs = world.scatter(jobs, root=0)

    tail_window = None if a.no_tail else a.tail_window
    results, nan_spectra, nan_points, tails = [], 0, 0, []
    report = max(1, len(jobs) // 10)
    tstart = time.perf_counter()
    t_setup = tstart - t_begin
    draw_times = []
    for k, (i, theta) in enumerate(jobs):
        t_draw = time.perf_counter()
        rng = np.random.default_rng([a.seed, i])     # same noise whatever the rank layout
        derived, nbad, tail = nb.teffRM(theta, re_params, args_instance, sigdist,
                                        a.sigphot, rng, tail_window)
        tails.append(tail)
        nan_points += nbad
        nan_spectra += nbad > 0
        results.append((i, np.concatenate((theta, derived))))
        draw_times.append(time.perf_counter() - t_draw)
        if root and (k + 1) % report == 0:
            dt = time.perf_counter() - tstart
            log(f"rank 0: {k + 1}/{len(jobs)} draws, {dt / (k + 1):.2f} s each")

    results = world.gather(results, root=0)
    nans = world.reduce(np.array([nan_spectra, nan_points]), op=MPI.SUM, root=0)
    tails = world.gather(tails, root=0)
    # set-up, first draw (compiles the GPU kernels with --backend jax) and the
    # mean of the later draws, per rank
    timing = world.gather((t_setup, draw_times[0] if draw_times else np.nan,
                           float(np.mean(draw_times[1:])) if len(draw_times) > 1 else np.nan),
                          root=0)
    if root:
        rows = sorted((r for chunk in results for r in chunk), key=lambda r: r[0])
        samplus = np.array([r[1] for r in rows])
        out = a.out or (prefix + ("_postprod_test.pk1" if a.test > 0 else "_postprod.pk1"))
        with open(out, "wb") as f:
            pickle.dump(samplus, f, pickle.HIGHEST_PROTOCOL)
        log(f"wrote {out}: {samplus.shape[0]} draws x {samplus.shape[1]} columns "
            f"(parameters + {', '.join(nb.DERIVED)}) in {time.perf_counter() - t0:.0f} s")
        tset = np.array(timing)
        setup, first, per = np.nanmax(tset[:, 0]), np.nanmax(tset[:, 1]), np.nanmean(tset[:, 2])
        log(f"timing: set-up {setup:.0f} s, first draw {first:.1f} s, then {per:.3f} s per "
            f"draw per rank ({world.size} ranks: {per / world.size:.4f} s per draw); "
            f"100000 draws would take ~{(setup + first + 1e5 * per / world.size) / 3600:.2f} h")
        log(f"NUGTIMING setup={setup:.3f} first={first:.3f} per_draw_rank={per:.5f} "
            f"ranks={world.size} nwave={nwave}")
        if tail_window:
            tq = np.nanpercentile(np.concatenate([np.asarray(t, float) for t in tails]), [16, 50, 84])
            log(f"Planck tail beyond {wl.max():.2f} um (scaled over the last "
                f"{tail_window} um): {100 * tq[1]:.2f}% of Fbol "
                f"(16-84%: {100 * tq[0]:.2f}-{100 * tq[2]:.2f}%)")
        else:
            log("no Planck tail added (--no-tail)")
        if nans[0]:
            log(f"note: {nans[0]} spectra had NaN fluxes ({nans[1]} points, set to 0)")
        for name, col in zip(nb.DERIVED, samplus[:, -len(nb.DERIVED):].T):
            q = np.nanpercentile(col, [16, 50, 84])
            log(f"  {name:9s} {q[1]:.4g} (+{q[2] - q[1]:.3g} / -{q[1] - q[0]:.3g})")
    world.Barrier()
    for win in windows:
        win.Unlock_all()
        win.Free()
    node.Free()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # one failed rank must not leave the others waiting in a collective
        traceback.print_exc()
        sys.stdout.flush()
        if MPI.COMM_WORLD.size > 1:
            MPI.COMM_WORLD.Abort(1)
        raise
