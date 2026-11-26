#!/usr/bin/env python
"""Per-stage timing of the Fortran forward model on synthetic inputs.

Builds a synthetic case of the requested size (no Linelists/ or Clouds/
needed) and times repeated ``marv_diag`` calls, reporting wall-clock time
for each stage: setup, line opacity, continuum (H- bff + Rayleigh + CIA),
clouds and radiative transfer. Cost depends on array sizes, not on the
values, so synthetic inputs give representative timings.

Run from the repository root, e.g.

    # R10K, 1-15 um, quick check
    python -m benchmarks.profile_forward --R 10000 --w1 1 --w2 15

    # target high-resolution case: R100K over 3-18 um, 10 gases, Mie cloud
    python -m benchmarks.profile_forward --R 100000 --w1 3 --w2 18 \\
        --ngas 10 --case mie_lognormal --json r100k.json

Memory: the line list alone needs ngas*nlayers*27*nwave*4 bytes
(about 12 GB for 10 gases, 64 layers at R100K, 3-18 um); request enough
memory in your batch job.
"""

import argparse
import json
import platform
import time

import numpy as np

from tests.forward_model import cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="clear", choices=cases.CASE_NAMES)
    ap.add_argument("--R", type=float, default=10000.0)
    ap.add_argument("--w1", type=float, default=1.0)
    ap.add_argument("--w2", type=float, default=15.0)
    ap.add_argument("--ngas", type=int, default=cases.DEFAULT_NGAS)
    ap.add_argument("--nlayers", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--gnostics", type=int, default=0, choices=(0, 1))
    ap.add_argument("--json", help="write results to this JSON file")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    inp = cases.build_case(a.case, R=a.R, w1=a.w1, w2=a.w2,
                           nlayers=a.nlayers, ngas=a.ngas)
    t_build = time.perf_counter() - t0
    nwave = inp["wavenum"].size
    ll_gb = inp["linelist"].nbytes / 1e9
    print(f"case={a.case} R={a.R:g} {a.w1}-{a.w2} um nwave={nwave} "
          f"ngas={a.ngas} nlayers={a.nlayers} linelist={ll_gb:.2f} GB "
          f"(built in {t_build:.1f} s)")

    rows, totals = [], []
    for i in range(a.repeat + 1):          # first call is a warm-up
        t0 = time.perf_counter()
        r = cases.run_fortran(inp, gnostics=a.gnostics, diag=True,
                              opacities=False, copy_inputs=False)
        dt = time.perf_counter() - t0
        if i > 0:
            rows.append(r["timing"])
            totals.append(dt)
    rows = np.array(rows)
    med = np.median(rows, axis=0)
    tot = float(np.median(totals))

    print(f"\nmedian of {a.repeat} calls (wall-clock seconds)")
    for name, t in zip(cases.STAGE_NAMES, med):
        print(f"  {name:10s} {t:9.4f}  {100 * t / tot:5.1f}%")
    other = tot - med.sum()
    print(f"  {'python/f2py':10s} {other:9.4f}  {100 * other / tot:5.1f}%")
    print(f"  {'total':10s} {tot:9.4f}")
    print(f"  per wavelength point: {1e6 * tot / nwave:.2f} us")

    if a.json:
        out = dict(vars(a), nwave=nwave, linelist_gb=ll_gb,
                   host=platform.node(), cpu=platform.processor(),
                   stages=dict(zip(cases.STAGE_NAMES, med.tolist())),
                   total=tot, all_totals=totals)
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
