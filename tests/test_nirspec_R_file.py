"""scripts/make_nirspec_R_file.py: Shajib et al. (2025) NIRSpec R-file."""
import importlib.util
import os
import types

import numpy as np
import pytest

import utils
from specops import region_indices

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "make_nirspec_R_file",
    os.path.join(_HERE, "..", "scripts", "make_nirspec_R_file.py"))
mk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk)


def test_pivot_resolution_matches_paper():
    # At the pivot sigma' = sigma'_piv, so sigma = sqrt(39.80^2 - 6.90^2).
    lam_piv = mk.SHAJIB2025[("FS", "G395H", "F290LP")][0]
    sig = np.sqrt(39.80**2 - 6.90**2)
    assert mk.sigma_inst(lam_piv) == pytest.approx(sig)
    assert mk.resolution(lam_piv) == pytest.approx(
        299792.458 / (2.355 * sig))


def test_resolution_rises_with_wavelength():
    wl = np.linspace(2.9, 5.2, 50)
    assert np.all(np.diff(mk.resolution(wl)) > 0)


def test_unknown_setup_raises():
    with pytest.raises(ValueError):
        mk.resolution(3.0, "FS", "G395H", "F170LP")


def _fake_g395h(tmp_path):
    wl = np.concatenate((np.arange(2.88, 3.684, 0.00067),
                         np.arange(3.788, 5.14, 0.00067)))
    obs = np.column_stack((wl, np.ones_like(wl), 0.01 * np.ones_like(wl)))
    path = tmp_path / "spec.dat"
    np.savetxt(path, obs, header="wave flux err\nfake")
    return path, obs.T


def test_split_at_detector_gap(tmp_path):
    path, obs = _fake_g395h(tmp_path)
    out = mk.make_R_file(path, tmp_path / "R.txt")
    wl, flags = out[:, 1], out[:, 2]
    assert np.all(flags[wl < 3.7] == 1) and np.all(flags[wl > 3.7] == 2)
    assert np.all(out[:, 3] == 0)
    assert np.all(np.diff(flags) >= 0)  # contiguous blocks, 1 then 2


def test_explicit_split_and_single_region(tmp_path):
    path, _ = _fake_g395h(tmp_path)
    out = mk.make_R_file(path, tmp_path / "R.txt", split=4.5)
    assert out[out[:, 1] < 4.5, 2].max() == 1
    out = mk.make_R_file(path, tmp_path / "R1.txt", n_regions=1)
    assert np.all(out[:, 2] == 1)


def test_no_gap_needs_explicit_split():
    with pytest.raises(ValueError):
        mk.tolerance_flags(np.linspace(3, 5, 100))


def test_loads_in_brewster(tmp_path):
    path, obs = _fake_g395h(tmp_path)
    mk.make_R_file(path, tmp_path / "R.txt")
    inst = utils.Instrument(wavelength_range=[2.85, 5.17],
                            R_file=str(tmp_path / "R.txt"), obspec=obs)
    assert len(inst.R) == obs.shape[1]
    np.testing.assert_allclose(inst.R, mk.resolution(obs[0]), rtol=1e-6)
    args = types.SimpleNamespace(logf_flag=inst.logf_flag,
                                 scales=inst.scales)
    regions = region_indices(args)
    assert [(lf, sf) for lf, sf, _ in regions] == [(1, 0), (2, 0)]
    assert sum(len(ix[0]) for _, _, ix in regions) == obs.shape[1]
