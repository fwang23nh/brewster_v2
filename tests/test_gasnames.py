"""utils.fortran_gasnames: blank-padded names; main CH4 isotopologue -> "ch4"."""

import warnings

import numpy as np
import pytest

import utils
from tests.forward_model import cases


def _rayleigh(names):
    inp = cases.build_case("clear")
    inp["gasnames"] = names
    return cases.run_fortran(inp, diag=True)["opd_rayleigh"]


@pytest.mark.parametrize("alias", ["ch4", "CH4", "12ch4", "12CH4", "12C1H4",
                                   "12c1h4", "iso_12C1H4"])
def test_main_isotopologue_recognised_by_fortran(alias):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        names = utils.fortran_gasnames(["h2o", alias, "co", "nh3", "k"])
    assert names.dtype == np.dtype("S15")
    assert names[1] == b"ch4".ljust(15)
    without = _rayleigh(utils.fortran_gasnames(["h2o", "xxx", "co", "nh3", "k"], warn=False))
    assert not np.array_equal(_rayleigh(names), without)


@pytest.mark.parametrize("other", ["13ch4", "iso_12ch3D", "c2h2", "hcn", "ch4_hitemp"])
def test_minor_isotopes_and_hydrocarbons_warn_and_are_not_ch4(other):
    with pytest.warns(UserWarning, match="CH4 not identified in gas list"):
        names = utils.fortran_gasnames(["h2o", other, "co", "nh3", "k"])
    assert names[1] == other.encode().ljust(15)
    ref = _rayleigh(utils.fortran_gasnames(["h2o", "xxx", "co", "nh3", "k"], warn=False))
    np.testing.assert_array_equal(_rayleigh(names), ref)


def test_no_warning_without_hydrocarbons():
    """Metal hydrides (CrH, CaH, FeH) are not mistaken for hydrocarbons."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        names = utils.fortran_gasnames(["h2o", "co", "co2", "crh", "cah", "feh", "K", "Na"])
    assert [n.strip() for n in names] == [b"h2o", b"co", b"co2", b"crh", b"cah", b"feh", b"K", b"Na"]


def test_no_warning_when_ch4_present_with_other_hydrocarbons():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utils.fortran_gasnames(["h2o", "ch4", "iso_12ch3D", "c2h2"])


def test_several_ch4_matches_warn():
    with pytest.warns(UserWarning, match="Several gases match CH4"):
        utils.fortran_gasnames(["ch4", "iso_12C1H4"])
