#!/usr/bin/env python
"""Write Fortran reference outputs for the synthetic forward-model cases.

Each case is saved as ``<outdir>/<case>.npz`` holding the inputs (prefixed
``in_``, except the large synthetic line list, which is regenerated
deterministically) and the Fortran outputs, including the per-stage
intermediates from ``marv_diag``. Load with :func:`load_reference`. These
files let a backend be validated on a machine where the Fortran extension
is not built.

Example
-------
    python -m tests.forward_model.make_references --outdir tests/forward_model/refs
    python -m tests.forward_model.make_references --R 100000 --w1 3 --w2 3.2 --cases clear
"""

import argparse
import time
from pathlib import Path

import numpy as np

from tests.forward_model import cases


def load_reference(path):
    """Return (inputs, outputs) dicts from a reference .npz file."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    inp = {k[3:]: (v.item() if v.ndim == 0 else v)
           for k, v in data.items() if k.startswith("in_")}
    inp["name"] = str(inp["name"])
    inp["linelist"] = cases.synthetic_linelist(
        inp["wavenum"], inp["press"], inp["linetemps"], len(inp["gasnames"]))
    out = {k: v for k, v in data.items()
           if not (k.startswith("in_") or k.startswith("grid_"))}
    return inp, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(Path(__file__).parent / "refs"))
    ap.add_argument("--cases", nargs="*", default=list(cases.CASE_NAMES))
    ap.add_argument("--R", type=float, default=1000.0)
    ap.add_argument("--w1", type=float, default=0.8)
    ap.add_argument("--w2", type=float, default=15.0)
    ap.add_argument("--nlayers", type=int, default=64)
    a = ap.parse_args(argv)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.cases:
        inp = cases.build_case(name, R=a.R, w1=a.w1, w2=a.w2, nlayers=a.nlayers)
        t0 = time.perf_counter()
        ref = cases.run_fortran(inp, gnostics=1, diag=True)
        dt = time.perf_counter() - t0
        arrays = {f"in_{k}": np.asarray(v) for k, v in inp.items() if k != "linelist"}
        arrays.update(grid_R=a.R, grid_w1=a.w1, grid_w2=a.w2)
        arrays.update(ref)
        np.savez_compressed(out / f"{name}.npz", **arrays)
        print(f"{name:16s} nwave={inp['wavenum'].size:7d}  fortran {dt:7.2f} s  -> {out / (name + '.npz')}")


if __name__ == "__main__":
    main()
