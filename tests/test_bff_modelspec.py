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
