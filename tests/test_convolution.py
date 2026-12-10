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


@pytest.mark.parametrize("pixel", [False, True])
def test_resolution_scale_matches_and_keeps_shapes(pixel):
    """A different resolution scale every call (retrieved resolution_scale,
    plus vrad shifts) gives the specops result and compiles only a couple of
    kernel shapes (each new shape is a GPU compile in every MPI rank)."""
    import specops
    from forward_model.backends import jax_conv
    rng = np.random.default_rng(3)
    wl = np.exp(np.linspace(np.log(2.85), np.log(5.17), 17866))
    fl = 1 + 0.2 * np.sin(wl * 300) + 0.1 * rng.random(wl.size)
    obs = np.linspace(2.9, 5.1, 3200)
    R = 2700 + 300 * (obs - 2.9)
    edges = specops.pixel_edges(obs) if pixel else None
    jax_conv._window_average.clear_cache()
    jax_conv._caches.clear()
    for k in range(40):
        s = rng.uniform(0.85, 1.15)
        w = wl * (1 + rng.normal(48, 3) / 3e5)
        out = jax_conv.conv_non_uniform_R(fl, w, R, obs, edges=edges, scale=s)
        if k % 10 == 0:
            ref = specops.conv_non_uniform_R(fl, w, R * s, obs, edges=edges)
            np.testing.assert_allclose(out, ref, rtol=1e-12)
            np.testing.assert_allclose(
                specops.conv_non_uniform_R(fl, w, R, obs, edges=edges, scale=s), ref, rtol=1e-14)
    assert jax_conv._window_average._cache_size() <= 2
    assert len(jax_conv._caches) == 1                  # cached per region, not per scale


@pytest.mark.parametrize("pixel", [False, True])
def test_whole_grid_fallback_on_device(pixel):
    """A model whose flux in the observed region is ~1e-9 of its peak fails
    the +-10 sigma tail check at every point; the whole-grid averages (now
    on the device, in blocks) must still match specops."""
    import specops
    from forward_model.backends import jax_conv
    wl = np.exp(np.linspace(np.log(2.85), np.log(5.17), 17866))
    fl = np.where(wl < 3.75, 1e-9, 1.0) * (1 + 0.1 * np.sin(wl * 300))
    obs = np.linspace(2.9, 3.68, 300)                 # 300 points: 3 blocks
    R = np.full(obs.size, 3000.0)
    edges = specops.pixel_edges(obs) if pixel else None
    out = jax_conv.conv_non_uniform_R(fl, wl, R, obs, edges=edges, scale=1.1)
    ref = specops.conv_non_uniform_R(fl, wl, R, obs, edges=edges, scale=1.1)
    np.testing.assert_allclose(out, ref, rtol=1e-12)


@pytest.mark.parametrize("pixel", [False, True])
def test_nan_model_returns_nan_quickly(pixel):
    """A NaN anywhere in the model gives NaN at every point (as the old
    whole-grid averages did), without the ~2 s of host work."""
    import time
    import specops
    from forward_model.backends import jax_conv
    wl = np.exp(np.linspace(np.log(2.85), np.log(5.17), 17866))
    fl = 1 + 0.1 * np.sin(wl * 300)
    fl[5000] = np.nan
    obs = np.linspace(2.9, 5.1, 3000)
    R = np.full(obs.size, 3000.0)
    edges = specops.pixel_edges(obs) if pixel else None
    # the old behaviour, computed point by point
    old = np.array([specops._lsf_average(fl, wl, i, obs[i], obs[i] / R[i] / 2.355, edges)[0]
                    for i in range(0, obs.size, 300)])
    assert np.all(np.isnan(old))
    t = time.perf_counter()
    a = specops.conv_non_uniform_R(fl, wl, R, obs, edges=edges)
    b = jax_conv.conv_non_uniform_R(fl, wl, R, obs, edges=edges)
    assert time.perf_counter() - t < 0.5
    assert np.all(np.isnan(a)) and np.all(np.isnan(b))
