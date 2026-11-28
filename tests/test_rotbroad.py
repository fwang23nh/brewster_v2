"""JAX rotational broadening matches rotBroadInt.rot_int_cmj."""

import types

import numpy as np
import pytest

from rotBroadInt import rot_int_cmj as reference

jax_rotbroad = pytest.importorskip("forward_model.backends.jax_rotbroad")


def _spectrum(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    wl = np.exp(np.linspace(np.log(2.85), np.log(5.17), n))
    return wl, 1e-15 * np.exp(-2 * rng.random(n)) * (1 + 0.5 * np.sin(300 * wl))


@pytest.mark.parametrize("vsini", [0.0, 3.7, 25.0, 99.0])
def test_matches_rot_int_cmj(vsini):
    wl, fl = _spectrum()
    np.testing.assert_allclose(jax_rotbroad.rot_int_cmj(wl, fl, vsini),
                               reference(wl, fl, vsini), rtol=1e-13, atol=0)


def test_geometry_is_rot_int_cmjs():
    r, sinth, area, tarea = jax_rotbroad.disk_geometry()
    assert (area > 0).sum() == 500 and np.isclose(area.sum(), tarea, rtol=1e-15)


def test_non_default_arguments_fall_back():
    wl, fl = _spectrum(500)
    np.testing.assert_array_equal(jax_rotbroad.rot_int_cmj(wl, fl, 20.0, dif=0.23),
                                  reference(wl, fl, 20.0, dif=0.23))


def test_proc_spec_choice(monkeypatch):
    import specops
    from rotBroadInt import rot_int_cmj
    specops._ROT_BROAD.clear()
    assert specops._rot_broad(types.SimpleNamespace(backend="fortran")) is rot_int_cmj
    monkeypatch.setenv("BREWSTER_JAX_ROTBROAD", "1")
    assert specops._rot_broad(types.SimpleNamespace(backend="jax")) is jax_rotbroad.rot_int_cmj
    monkeypatch.setenv("BREWSTER_JAX_ROTBROAD", "0")
    assert specops._rot_broad(types.SimpleNamespace(backend="jax")) is rot_int_cmj
    specops._ROT_BROAD.clear()
