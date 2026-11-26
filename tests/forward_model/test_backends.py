"""Backend interface: registry, caching, and Fortran backend == marv."""

import types

import numpy as np
import pytest

from forward_model import backends
from tests.forward_model import cases


@pytest.mark.parametrize("gnostics", [0, 1])
@pytest.mark.parametrize("name", cases.CASE_NAMES)
def test_fortran_backend_matches_marv(name, gnostics):
    inp = cases.build_case(name)
    ref = cases.run_fortran(inp, gnostics=gnostics)
    data, state = cases.to_backend_inputs(inp)
    res = backends.create_backend("fortran", data).compute_spectrum(state, gnostics)
    np.testing.assert_array_equal(res.wavelength, ref["wavelength"])
    np.testing.assert_array_equal(res.flux, ref["flux"])
    if gnostics:
        np.testing.assert_array_equal(res.cloud_phot_press, ref["cloud_phot_press"])
        np.testing.assert_array_equal(res.other_phot_press, ref["other_phot_press"])
        np.testing.assert_array_equal(res.cfunc, ref["cfunc"])
    else:
        assert res.cfunc is None
        assert res.cloud_phot_press.shape == (1, 1)


def test_backend_reusable_across_states():
    """One instance, many states (as in a retrieval)."""
    inp = cases.build_case("mie_lognormal")
    data, state = cases.to_backend_inputs(inp)
    fm = backends.create_backend("fortran", data)
    first = fm.compute_spectrum(state).flux.copy()
    state.temp = state.temp * 1.05
    hotter = fm.compute_spectrum(state).flux
    state.temp = inp["temp"]
    again = fm.compute_spectrum(state).flux
    assert not np.array_equal(first, hotter)
    np.testing.assert_array_equal(first, again)


def test_registry():
    assert "fortran" in backends.available_backends()
    with pytest.raises(ValueError, match="unknown forward-model backend"):
        backends.get_backend_class("nope")
    with pytest.raises(NotImplementedError):
        backends.get_backend_class("jax")


def _fake_run(inp, backend=None):
    """Minimal stand-ins for args_instance and the settings module."""
    args = types.SimpleNamespace(
        inwavenum=inp["wavenum"], press=inp["press"],
        inlinetemps=inp["linetemps"], gasnames=inp["gasnames"],
        gasmass=inp["molmass"], ciatemps=inp["ciatemps"],
        miewave=np.array([]), mierad=np.array([]))
    if backend is not None:
        args.backend = backend
    settings = types.SimpleNamespace(linelist=inp["linelist"], cia=inp["cia"],
                                     cloudata=np.zeros((0, 0)))
    return args, settings


def test_backend_for_caches_and_rebuilds():
    backends.clear_cache()
    inp = cases.build_case("clear")
    args, settings = _fake_run(inp)                 # no .backend -> default
    fm = backends.backend_for(args, settings)
    assert fm.name == backends.DEFAULT_BACKEND
    assert backends.backend_for(args, settings) is fm
    # cloud-free runs get valid placeholder cloud arrays
    assert fm.data.clouddata.shape == (1, 3, 1, 1)
    # replacing the opacity table must give a new backend
    settings.linelist = inp["linelist"].copy(order="F")
    assert backends.backend_for(args, settings) is not fm
    backends.clear_cache()


def test_backend_for_matches_marv_on_clear_case():
    backends.clear_cache()
    inp = cases.build_case("clear")
    args, settings = _fake_run(inp, backend="fortran")
    _, state = cases.to_backend_inputs(inp)
    res = backends.backend_for(args, settings).compute_spectrum(state)
    np.testing.assert_array_equal(res.flux, cases.run_fortran(inp, gnostics=0)["flux"])
    backends.clear_cache()
