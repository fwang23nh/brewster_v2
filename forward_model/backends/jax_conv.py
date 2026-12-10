"""Instrumental convolution (specops.conv_non_uniform_R) in JAX.

Same algorithm as ``specops.conv_non_uniform_R``: each observed point is a
Gaussian average (FWHM = wl / (R * scale)) of the model over a +-10 sigma
window, with the same tail check and the same whole-grid fallback (done on
the host, with the original code, for the rare points that need it). With
edges=(lower, upper) pixel edges the Gaussian is also averaged over each
pixel (post-pixelized LSF).

What depends only on the observed grid, R and the pixel edges is kept on the
device per observed region. A retrieved resolution scale (``scale``) does
not change that: it is passed with each call. Each call works out the
window bounds on the host (np.searchsorted, cheap) and sends them in one
array with the flux; all points of a region go to one kernel whose window
length W is the next power of two above the widest window. So per region
there are only a couple of compiled shapes, however the scale and the
dlambda/vrad shift move the windows. (An earlier version grouped points by
window length and padded the group sizes, so a varying scale kept making
new shapes: each one a GPU compile in every rank, which stalled the W0415
R-file retrieval.)
"""

from __future__ import annotations

from functools import partial

import numpy as np

from . import jax_backend  # noqa: F401  (switches on 64-bit mode)
import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr

SIGMA_LIMIT = 10.0
_MIN_W = 32


@partial(jax.jit, static_argnames=("W", "pixel"))
def _window_average(flux, wl, plan, center, R, scale, lo, hi, W, pixel):
    # plan rows: first model index, window length (0: not windowed here)
    lower, width = plan[0], plan[1]
    sigma = (center / (R * scale)) / 2.355            # as specops
    cols = jnp.arange(W)
    j = jnp.minimum(lower[:, None] + cols[None, :], wl.shape[0] - 1)
    inside = cols[None, :] < width[:, None]
    x = wl[j]
    if pixel:
        # Gaussian averaged over the pixel [lo, hi] (see specops.pixel_lsf_weights)
        l, h = lo[:, None], hi[:, None]
        u = (x - l) / sigma[:, None]
        v = (x - h) / sigma[:, None]
        kernel = jnp.where(x < 0.5 * (l + h), ndtr(u) - ndtr(v), ndtr(-v) - ndtr(-u))
    else:
        kernel = jnp.exp(-((x - center[:, None]) ** 2) / (2 * sigma[:, None] ** 2))
    weights = jnp.where(inside, kernel, 0.0)
    total = jnp.sum(weights, axis=1)
    safe = jnp.where(total > 0, total, 1.0)
    out = jnp.sum(flux[j] * (weights / safe[:, None]), axis=1)
    return out, total


_FULL_BLOCK = 128      # points per whole-grid fallback kernel call


@partial(jax.jit, static_argnames=("pixel",))
def _full_average(flux, wl, center, sigma, lo, hi, pixel):
    """specops._lsf_average over the whole model grid for a block of points."""
    x = wl[None, :]
    if pixel:
        l, h = lo[:, None], hi[:, None]
        u = (x - l) / sigma[:, None]
        v = (x - h) / sigma[:, None]
        w = jnp.where(x < 0.5 * (l + h), ndtr(u) - ndtr(v), ndtr(-v) - ndtr(-u))
    else:
        w = jnp.exp(-((x - center[:, None]) ** 2) / (2 * sigma[:, None] ** 2))
    total = jnp.sum(w, axis=1)
    return jnp.sum(flux[None, :] * (w / total[:, None]), axis=1)


def _same(a, b):
    return b is not None and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


class _Cache:
    """What depends only on the observed grid, R and the pixel edges."""

    def __init__(self, obs_wl, R, device, edges=None):
        self.device, self.obs, self.R = device, obs_wl.copy(), R.copy()
        self.edges = None if edges is None else (edges[0].copy(), edges[1].copy())
        self.pixel = edges is not None
        self.lo, self.hi = (self.obs, self.obs) if edges is None else self.edges
        self.obs_ok = bool(np.all(np.isfinite(obs_wl)) and np.all(obs_wl > 0)
                           and np.all(np.isfinite(R)) and np.all(R > 0))
        put = partial(jax.device_put, device=device)
        self.center_dev = put(np.asarray(obs_wl, dtype=np.float64))
        self.R_dev = put(np.asarray(R, dtype=np.float64))
        self.lo_dev = put(np.asarray(self.lo, dtype=np.float64))
        self.hi_dev = put(np.asarray(self.hi, dtype=np.float64))
        self.tail_weight = (float(ndtr(-SIGMA_LIMIT)) if self.pixel
                            else float(np.exp(-0.5 * SIGMA_LIMIT ** 2)))
        self.wl = None                       # model grid (host copy) and its device copy

    def matches(self, obs_wl, R, device, edges=None):
        if (edges is None) != (self.edges is None):
            return False
        if edges is not None and not (_same(edges[0], self.edges[0])
                                      and _same(edges[1], self.edges[1])):
            return False
        return self.device is device and _same(obs_wl, self.obs) and _same(R, self.R)

    def model_side(self, model_wl):
        if not _same(model_wl, self.wl):
            ok = bool(np.all(np.isfinite(model_wl)) and np.all(model_wl[1:] >= model_wl[:-1]))
            self.wl, self.wl_ok = model_wl.copy(), ok
            self.wl_dev = jax.device_put(np.asarray(model_wl, dtype=np.float64), self.device)
        return self.wl_ok


_caches = []          # one per observed region (R-file regions are separate calls)
_MAX_CACHES = 16


def _cache_for(obs_wl, R, device, edges=None):
    for c in _caches:
        if c.matches(obs_wl, R, device, edges):
            return c
    c = _Cache(obs_wl, R, device, edges)
    _caches.insert(0, c)
    del _caches[_MAX_CACHES:]
    return c


def conv_non_uniform_R(model_flux, model_wl, R, obs_wl, device=None, edges=None, scale=1.0):
    """Drop-in replacement for specops.conv_non_uniform_R."""
    import specops

    model_flux = np.asarray(model_flux)
    model_wl = np.asarray(model_wl)
    R = np.asarray(R)
    obs_wl = np.asarray(obs_wl)
    scale = float(scale)
    if edges is not None:
        edges = (np.asarray(edges[0], dtype=float), np.asarray(edges[1], dtype=float))
    if model_flux.size and np.isnan(model_flux).any():
        # all NaN, as specops (see there); used to take ~2 s on the host and
        # hold up every rank (W0415 R-file run: proposals with very cold layers)
        return np.full(obs_wl.shape, np.nan)
    regular = (model_wl.ndim == 1 and model_wl.size and model_flux.shape == model_wl.shape
               and obs_wl.ndim == 1 and obs_wl.size
               and np.issubdtype(obs_wl.dtype, np.floating)
               and R.shape == obs_wl.shape
               and np.isfinite(scale) and scale > 0
               and np.all(np.isfinite(model_flux))
               and (edges is None or (edges[0].shape == obs_wl.shape
                                      and edges[1].shape == obs_wl.shape)))
    if not regular:
        return specops.conv_non_uniform_R(model_flux, model_wl, R, obs_wl, edges=edges,
                                          scale=scale)
    cache = _cache_for(obs_wl, R, device, edges)
    if not (cache.obs_ok and cache.model_side(model_wl)):
        return specops.conv_non_uniform_R(model_flux, model_wl, R, obs_wl, edges=edges,
                                          scale=scale)

    sigmas = (obs_wl / (R * scale)) / 2.355           # as specops
    n_model = model_wl.size
    lower = np.searchsorted(model_wl, cache.lo - SIGMA_LIMIT * sigmas, side="left")
    upper = np.searchsorted(model_wl, cache.hi + SIGMA_LIMIT * sigmas, side="right")
    width = upper - lower
    windowed = (width > 0) & (width < n_model)
    out = np.zeros_like(obs_wl)
    fallback = [np.flatnonzero(~windowed)]
    if windowed.any():
        W = int(2 ** np.ceil(np.log2(max(int(width[windowed].max()), _MIN_W))))
        plan = np.stack([np.where(windowed, lower, 0), np.where(windowed, width, 0)]
                        ).astype(np.int32)
        f_dev, plan_dev = jax.device_put(
            (np.asarray(model_flux, dtype=np.float64), plan), cache.device)
        flux, total = jax.device_get(_window_average(
            f_dev, cache.wl_dev, plan_dev, cache.center_dev, cache.R_dev, scale,
            cache.lo_dev, cache.hi_dev, W, cache.pixel))
        idx = np.flatnonzero(windowed)
        flux, total = flux[idx], total[idx]
        peak_flux = np.max(np.abs(model_flux.astype(np.result_type(model_flux, float),
                                                    copy=False)))
        omitted = (n_model - width[idx]) * cache.tail_weight
        # same tail check as specops; failures use the whole grid
        good = (peak_flux + np.abs(flux)) * omitted <= 1e-12 * np.abs(flux) * total
        out[idx[good]] = flux[good]
        fallback.append(idx[~good])
    fb = np.concatenate(fallback).astype(int)
    if fb.size:
        # Whole-grid averages, on the device in fixed-size blocks. These are
        # rare (windows past the grid edge, or a model whose flux here is
        # ~1e-8 of its peak, where the +-10 sigma tail check fails), but one
        # such proposal used to take ~1-2 s on the host and hold up every
        # rank (W0415 R-file run).
        f_dev = jax.device_put(np.asarray(model_flux, dtype=np.float64), cache.device)
        for start in range(0, fb.size, _FULL_BLOCK):
            idx = fb[start:start + _FULL_BLOCK]
            pad = np.concatenate([idx, np.full(_FULL_BLOCK - idx.size, idx[0])])
            args = [np.asarray(a[pad], dtype=np.float64)
                    for a in (obs_wl, sigmas, cache.lo, cache.hi)]
            vals = jax.device_get(_full_average(f_dev, cache.wl_dev, *args, cache.pixel))
            out[idx] = vals[:idx.size]
    return out
