"""examples/G395H_GPU/G395H_GPU_TEMPLATE.py runs as written (both instrument
set-ups, with and without the metallicity prior): it sets up the retrieval
and its starting walkers give a finite log-probability. Synthetic G395H-like
data, R-file from scripts/make_nirspec_R_file.py, synthetic opacities."""
import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.modules.setdefault("pymultinest", types.ModuleType("pymultinest"))   # not needed here

TEMPLATE = ROOT / "examples" / "G395H_GPU" / "G395H_GPU_TEMPLATE.py"


def _load_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _set(src, name, value):
    """Replace the template's `NAME = ...` line."""
    new, n = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", src, count=1, flags=re.M)
    assert n == 1, name
    return new


@pytest.mark.parametrize("use_r_file, use_mh", [(True, False), (False, False), (True, True)])
def test_template_sets_up_a_retrieval(tmp_path, monkeypatch, use_r_file, use_mh):
    import retrieval_run
    import settings
    import test_module
    import utils
    from benchmarks.profile_likelihood import install_synthetic_opacities
    from tests.forward_model import cases

    # G395H-like data: NRS1 and NRS2 with a gap, ~2 pixels per resolution element
    wl = np.concatenate([np.linspace(2.88, 3.684, 300), np.linspace(3.788, 5.14, 400)])
    obs = tmp_path / "obs.dat"
    np.savetxt(obs, np.column_stack([wl, np.full(wl.size, 1e-15), np.full(wl.size, 1e-17)]))
    rfile = tmp_path / "R.txt"
    _load_script(ROOT / "scripts" / "make_nirspec_R_file.py", "make_nirspec_R_file") \
        .make_R_file(str(obs), str(rfile))

    src = TEMPLATE.read_text()
    for name, value in [("OBS_FILE", str(obs)), ("R_FILE", str(rfile)),
                        ("OUTDIR", str(tmp_path) + "/"), ("BACKEND", "fortran"),
                        ("USE_R_FILE", use_r_file), ("USE_MH_PRIOR", use_mh)]:
        src = _set(src, name, value)

    install_synthetic_opacities(utils, 3000.0, 2.85, 5.17)
    seen = {}

    def fake_run(re_params, model, io):
        args = settings.runargs
        settings.cia = args.cia
        settings.linelist = cases.synthetic_linelist(args.inwavenum, args.press,
                                                     args.inlinetemps, len(args.gaslist))
        settings.cloudata = args.cloudata
        names = utils.get_all_parametres(re_params.dictionary)[0]
        model.ndim = len(names)
        model.nwalkers = 16 * model.ndim
        r2d2 = (71492e3) ** 2 / (model.dist * 3.086e16) ** 2
        d = re_params.dictionary['refinement_params']['params']
        d['r2d2']['MC_init_dis'] = ['normal', r2d2, 0.1 * r2d2]
        for p in names:
            if p.startswith('tolerance_parameter'):
                d[p]['MC_init_dis'] = ['customized',
                                       retrieval_run.tolerance_parameter_customized_distribution]
        np.random.seed(1)
        p0 = utils.MC_P0_gen(re_params.dictionary, model, args)
        seen.update(names=names, io=io, model=model,
                    lnprob=[test_module.lnprob(th, re_params) for th in p0[:4]])

    monkeypatch.setattr(retrieval_run, "brewster_reterieval_run", fake_run)
    exec(compile(src, str(TEMPLATE), "exec"), {"__name__": "__main__"})

    names = seen["names"]
    assert seen["io"].runname == "MyObject_G395H_R30K"
    assert seen["model"].niter == 30000 and seen["model"].backend == "fortran"
    assert ("resolution_scale" in names) == use_r_file
    assert sum(p.startswith("tolerance_parameter") for p in names) == (2 if use_r_file else 1)
    assert {"vrad", "vsini"} <= set(names)
    assert np.all(np.isfinite(seen["lnprob"])), seen["lnprob"]
