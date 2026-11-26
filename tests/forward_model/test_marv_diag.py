"""marv_diag must give exactly the same results as marv, and sane intermediates."""

import numpy as np
import pytest

from tests.forward_model import cases


@pytest.mark.parametrize("name", cases.CASE_NAMES)
def test_marv_diag_matches_marv(name):
    inp = cases.build_case(name)
    plain = cases.run_fortran(inp, diag=False)
    diag = cases.run_fortran(inp, diag=True)
    for key in plain:
        np.testing.assert_array_equal(plain[key], diag[key], err_msg=key)


@pytest.mark.parametrize("name", cases.CASE_NAMES)
def test_intermediates_sane(name):
    inp = cases.build_case(name)
    d = cases.run_fortran(inp, diag=True)
    assert np.all(np.isfinite(d["flux"])) and np.all(d["flux"] > 0)
    np.testing.assert_allclose(d["layer_temp"], inp["temp"])
    np.testing.assert_allclose(d["layer_press"], inp["press"], rtol=1e-6)
    for k in ("lines", "cia", "rayleigh", "hmbff", "cloud_ext", "cloud_scat"):
        assert np.all(d[f"opd_{k}"] >= 0), k
    if name.startswith("clear"):
        assert not d["opd_cloud_ext"].any()
    else:
        assert d["opd_cloud_ext"].max() > 0
    if inp["do_bff"]:
        assert d["opd_hmbff"].max() > 0
    else:
        assert not d["opd_hmbff"].any()
