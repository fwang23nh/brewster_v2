"""utils.get_opacities (vectorised) must match the original per-wavenumber loops."""

import pickle

import h5py
import numpy as np
import pytest
from scipy.interpolate import interp1d

import utils

GASES = ("h2o", "ch4")


@pytest.fixture(scope="module")
def opacity_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("lines")
    rng = np.random.default_rng(0)
    nu = np.linspace(500.0, 12000.0, 3000)
    P = np.logspace(-4, 2.5, 18)
    T = np.geomspace(75.0, 3000.0, 8)
    for g in GASES:
        sig = 10 ** (-22 + rng.normal(0, 1.5, (P.size, T.size, nu.size)))
        sig[:, :, ::397] = 0.0  # zero cross-sections -> -inf in log space
        with open(d / f"{g}.pic", "wb") as f:
            pickle.dump((nu, P, T, sig), f)
        with h5py.File(d / f"{g}.hdf5", "w") as f:
            G = f.create_group(g)
            G["nu"] = nu
            G["T"] = T.astype("float32")
            G["log(P)"] = np.log10(P)
            G["log(sigma)"] = np.log10(np.where(sig > 0, sig, 1e-60)) - 4  # m^2
    (d / "list_pic.dat").write_text("1 h2o 18.0 h2o.pic\n2 ch4 16.0 ch4.pic\n")
    (d / "list_h5.dat").write_text("1 h2o 18.0 h2o.hdf5\n2 ch4 16.0 ch4.hdf5\n")
    return d


def _reference_loop(d, ext, press, w1, w2):
    """The original per-(temperature, wavenumber) implementation."""
    out = None
    for ig, g in enumerate(GASES):
        if ext == "pic":
            with open(d / f"{g}.pic", "rb") as f:
                nu, P, T, sig = pickle.load(f)
            logsig, logP, kw = np.log10(sig), np.log10(P), {}
        else:
            with h5py.File(d / f"{g}.hdf5", "r") as f:
                nu = f[g]["nu"][:]
                T = f[g]["T"][:]
                logP = f[g]["log(P)"][:]
                logsig = f[g]["log(sigma)"][:] + 4.0
            kw = dict(bounds_error=False, fill_value="extrapolate")
        idx = np.where((nu >= 1e4 / w2) & (nu <= 1e4 / w1))[0]
        if out is None:
            out = np.zeros((len(GASES), press.size, T.size, idx.size), dtype="float32")
        for i in range(T.size):
            for jj, j in enumerate(idx):
                out[ig, :, i, jj] = interp1d(logP, logsig[:, i, j], **kw)(np.log10(press))
    out[~np.isfinite(out)] = -50.0
    return out


@pytest.mark.parametrize("ext, press", [
    ("pic", np.logspace(-4, 2.4, 64)),
    ("hdf5", np.logspace(-4.5, 2.8, 64)),   # includes extrapolation
])
def test_get_opacities_matches_loop(opacity_files, ext, press):
    d = opacity_files
    xlist = d / ("list_pic.dat" if ext == "pic" else "list_h5.dat")
    new = utils.get_opacities(list(GASES), 1.0, 15.0, press, str(d) + "/", str(xlist))
    ref = _reference_loop(d, ext, press, 1.0, 15.0)
    assert new.dtype == np.float32 and new.flags["F_CONTIGUOUS"]
    np.testing.assert_array_equal(new, ref)
