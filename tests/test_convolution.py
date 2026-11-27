"""JAX instrumental convolution and cached R-file regions match the originals."""

import types

import numpy as np
import pytest

import specops
from tests.forward_model import cases

jax_conv = pytest.importorskip("forward_model.backends.jax_conv")


def _grid(w1, w2, R):
    return np.sort(1e4 / cases.wavenumber_grid(w1, w2, R))


def _cases():
    rng = np.random.default_rng(3)
    wl = _grid(3, 6, 30000)
    fl = 1e-15 * (1 + 0.5 * np.sin(wl * 300)) * np.exp(-rng.random(wl.size))
    obs = np.sort(rng.uniform(3.1, 5.9, 800))
    yield "constant R", fl, wl, np.full(obs.size, 2700.0), obs
    yield "mixed R", fl, wl, rng.uniform(80, 3000, obs.size), obs
    spiky = fl.copy()
    spiky[::3000] = 1e-9                         # far-away spikes: tails matter
    yield "fallbacks", spiky, wl, rng.uniform(80, 3000, obs.size), obs
    yield "outside grid", fl, wl, np.full(4, 1000.0), np.array([2.0, 3.0, 7.0, 4.5])
    yield "empty", fl, wl, np.zeros(0), np.zeros(0)


@pytest.mark.parametrize("name, flux, wl, R, obs", list(_cases()))
def test_jax_convolution_matches_specops(name, flux, wl, R, obs):
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = specops.conv_non_uniform_R(flux, wl, R, obs)
        out = jax_conv.conv_non_uniform_R(flux, wl, R, obs)
    assert out.shape == ref.shape
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    ok = np.isfinite(ref)
    np.testing.assert_allclose(out[ok], ref[ok], rtol=1e-13, atol=0)


def test_region_indices_cached_and_correct():
    logf = np.array([1., 1., 2., 2., 3., 1.])
    scales = np.array([0., 0., 1., 1., 2., 0.])
    args = types.SimpleNamespace(logf_flag=logf, scales=scales)
    regions = specops.region_indices(args)
    expect = np.unique(np.vstack((logf, scales)).T, axis=0)
    assert [(a, b) for a, b, _ in regions] == [tuple(r) for r in expect]
    for lf, sf, idx in regions:
        np.testing.assert_array_equal(idx[0], np.flatnonzero((logf == lf) & (scales == sf)))
    assert specops.region_indices(args) is regions          # cached
    args.scales = scales.copy()
    assert specops.region_indices(args) is not regions      # recomputed if replaced


def test_jax_convolution_cache_follows_grid_changes():
    """Regions alternate and the model grid shifts (dlambda/vrad): no stale windows."""
    rng = np.random.default_rng(5)
    wl = _grid(3, 6, 30000)
    fl = 1e-15 * (1 + 0.5 * np.sin(wl * 300))
    regions = [np.sort(rng.uniform(a, b, 300)) for a, b in ((3.1, 4), (4.2, 5.9))]
    Rs = [np.full(300, 2700.0), rng.uniform(80, 3000, 300)]
    for shift in (0.0, 0.0, 1e-4, 1e-4, -3e-4):
        for obs, R in zip(regions, Rs):
            ref = specops.conv_non_uniform_R(fl, wl + shift, R, obs)
            out = jax_conv.conv_non_uniform_R(fl, wl + shift, R, obs)
            np.testing.assert_allclose(out, ref, rtol=1e-13, atol=0)
    obs, R = regions[0], Rs[0]
    np.testing.assert_allclose(jax_conv.conv_non_uniform_R(2 * fl, wl, R, obs),
                               specops.conv_non_uniform_R(2 * fl, wl, R, obs), rtol=1e-13)
