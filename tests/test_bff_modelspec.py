"""modelspec with do_bff = 1 (free chemistry): the bff array carries e-, H,
H-, H2 and He from the chemical equilibrium table; a layer whose retrieved
gases alone sum to >= 1 gives no spectrum (NaN)."""
import argparse
import tempfile

import numpy as np
import pytest

pytest.importorskip("jax")


@pytest.fixture(scope="module")
def run():
    from benchmarks.profile_likelihood import build_run
    a = argparse.Namespace(backend="fortran", R=2000.0, w1=1.0, w2=5.0, obs_R=200.0,
                           obs_sampling=2.0, xpath=None, xlist=None, cloudpath=None)
    with tempfile.TemporaryDirectory() as tmp:
        return build_run(a, tmp)


def test_bff_has_five_species(run):
    rp, theta, args = run
    assert args.do_bff == 1 and args.bff_raw.shape[-1] == 5


def test_backends_agree_and_flag_overfull_layers(run):
    import utils
    import test_module
    rp, theta, args = run
    out = {}
    for backend in ("fortran", "jax"):
        args.backend = backend
        out[backend] = test_module.modelspec(theta, rp, args, 0)[0]
    args.backend = "fortran"
    f, j = out["fortran"][1], out["jax"][1]
    assert np.all(np.isfinite(f))
    np.testing.assert_allclose(j, f, rtol=5e-5)

    names = utils.get_all_parametres(rp.dictionary)[0]
    bad = list(theta)
    bad[names.index("h2o")] = 0.0                     # log VMR 0: H2O alone fills each layer
    spec = test_module.modelspec(bad, rp, args, 0)[0]
    assert np.all(np.isnan(spec[1]))


# ---- chemical equilibrium (chemeq = 1) ----

@pytest.fixture(scope="module")
def run_ce():
    from benchmarks.profile_likelihood import build_run
    a = argparse.Namespace(backend="fortran", R=2000.0, w1=1.0, w2=5.0, obs_R=200.0,
                           obs_sampling=2.0, xpath=None, xlist=None, cloudpath=None,
                           chemeq=1)
    with tempfile.TemporaryDirectory() as tmp:
        return build_run(a, tmp)


def _bff_and_flux(theta, rp, args, backend):
    """modelspec's spectrum, plus the bff array it gave the backend."""
    import test_module
    from forward_model import backends
    args.backend = backend
    fm = backends.backend_for(args)
    seen = {}
    orig = fm.compute_spectrum

    def spy(state, gnostics):
        seen["bff"] = np.array(state.bff)
        return orig(state, gnostics)

    fm.compute_spectrum = spy
    try:
        spec = test_module.modelspec(theta, rp, args, 0)[0]
    finally:
        fm.compute_spectrum = orig
        args.backend = "fortran"
    return seen["bff"], spec[1]


def test_ce_table_leading_columns(run_ce):
    """gases_myP: e-, H, H-, H2, He, then the requested gases."""
    import pickle
    import utils
    rp, theta, args = run_ce
    met, co, T, P, names, ab = pickle.load(
        open(utils._DATA_DIR / "chem_eq_tables_P3K.pic", "rb"))
    names = list(names)
    cols = [names.index(sp) for sp in utils.BFF_SPECIES]
    cols += [[n.lower() for n in names].index(g) for g in args.gaslist]
    assert args.gases_myP.shape[-1] == len(cols) == 5 + len(args.gaslist)
    logp = np.log10(args.press)
    assert P.min() <= logp.min() and logp.max() <= P.max()
    for im, ic, it in [(6, 2, 0), (0, 0, 30), (12, 5, 59), (3, 4, 45)]:
        expect = np.array([np.interp(logp, P, np.log10(ab[im, ic, it, :, c])) for c in cols]).T
        np.testing.assert_allclose(args.gases_myP[im, ic, it], expect, rtol=1e-12, atol=1e-12)


def test_ce_bff_has_five_rows_and_backends_agree(run_ce):
    rp, theta, args = run_ce
    bff_f, f = _bff_and_flux(theta, rp, args, "fortran")
    bff_j, j = _bff_and_flux(theta, rp, args, "jax")
    assert bff_f.shape[0] == 5 and args.do_bff == 1
    np.testing.assert_array_equal(bff_f, bff_j)
    assert np.all(np.isfinite(f))
    np.testing.assert_allclose(j, f, rtol=5e-5)


def test_ce_old_three_column_runargs_unchanged(run_ce):
    """Runargs pickled before the change (3 leading columns) keep the 3-row
    bff and the old H2/He split."""
    rp, theta, args = run_ce
    new = args.gases_myP
    _, f5 = _bff_and_flux(theta, rp, args, "fortran")
    try:
        args.gases_myP = np.delete(new, [3, 4], axis=-1)
        bff3, f3 = _bff_and_flux(theta, rp, args, "fortran")
        _, j3 = _bff_and_flux(theta, rp, args, "jax")
    finally:
        args.gases_myP = new
    assert bff3.shape[0] == 3
    np.testing.assert_allclose(j3, f3, rtol=5e-5)
    assert not np.allclose(f3, f5, rtol=1e-6, atol=0)
