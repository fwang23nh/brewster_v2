"""utils.fortran_gasnames: blank-padded names, CH4 aliases mapped to "ch4"."""

import warnings

import numpy as np
import pytest

import utils
from tests.forward_model import cases


@pytest.mark.parametrize("alias", ["ch4", "CH4", "iso_12C1H4", "12C1H4", "ch4_hitemp"])
def test_ch4_aliases_recognised_by_fortran(alias):
    names = utils.fortran_gasnames(["h2o", alias, "co", "nh3", "k"])
    assert names.dtype == np.dtype("S15")
    assert names[1] == b"ch4".ljust(15)
    inp = cases.build_case("clear")
    inp["gasnames"] = names
    with_ch4 = cases.run_fortran(inp, diag=True)["opd_rayleigh"]
    inp["gasnames"] = utils.fortran_gasnames(["h2o", "xxx", "co", "nh3", "k"])
    without = cases.run_fortran(inp, diag=True)["opd_rayleigh"]
    assert not np.array_equal(with_ch4, without)


def test_other_names_unchanged_and_blank_padded():
    names = utils.fortran_gasnames(["h2o", "co2", "K"])
    assert list(names) == [b"h2o".ljust(15), b"co2".ljust(15), b"K".ljust(15)]


def test_several_ch4_like_gases_warn():
    with pytest.warns(UserWarning, match="Several gases look like CH4"):
        utils.fortran_gasnames(["ch4", "iso_12C1H4"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utils.fortran_gasnames(["h2o", "ch4"])
