"""Instrumental convolution (specops.conv_non_uniform_R) in JAX.

Same algorithm as ``specops.conv_non_uniform_R``: each observed point is a
Gaussian average (FWHM = wl / R) of the model over a +-10 sigma window,
with the same tail check and the same whole-grid fallback (done on the
host, with the original code, for the rare points that need it).

Window bounds are found on the host (np.searchsorted) and, with the grids
and R, kept on the device between calls (redone only if the model grid
changes, e.g. a dlambda/vrad shift), so a call sends just the flux; the
weighted sums run on the device. Points are grouped by window length into
power-of-two buckets and the counts are padded, so only a handful of array
shapes are ever compiled even though the windows shift with dlambda/vrad.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from . import jax_backend  # noqa: F401  (switches on 64-bit mode)
import jax
import jax.numpy as jnp

SIGMA_LIMIT = 10.0
_PAD_POINTS = 256


@partial(jax.jit, static_argnames=("W",))
def _window_average(flux, wl, plan, center_all, sigma_all, W):
    # plan rows: observed-point index, first model index, window length
    sel, lower, width = plan[0], plan[1], plan[2]
    center = center_all[sel]
    sigma = sigma_all[sel]
    cols = jnp.arange(W)
    j = jnp.minimum(lower[:, None] + cols[None, :], wl.shape[0] - 1)
    inside = cols[None, :] < width[:, None]
    weights = jnp.where(inside,
                        jnp.exp(-((wl[j] - center[:, None]) ** 2)
                                / (2 * sigma[:, None] ** 2)), 0.0)
    total = jnp.sum(weights, axis=1)
    out = jnp.sum(flux[j] * (weights / total[:, None]), axis=1)
    return out, total


def _same(a, b):
    return b is not None and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


class _Cache:
    """What depends only on the grids and R, kept between calls.

    In a retrieval the observed grid and R never change, and the model grid
    changes only if dlambda/vrad shift it; then just the windows are redone.
    """

    def __init__(self, obs_wl, R, device):
        ok = bool(np.all(np.isfinite(obs_wl)) and np.all(obs_wl > 0)
                  and np.all(np.isfinite(R)) and np.all(R > 0))
        sig = (obs_wl / R) / 2.355
        put = partial(jax.device_put, device=device)
        self.device, self.obs, self.R = device, obs_wl.copy(), R.copy()
        self.obs_ok, self.sigmas = ok, sig
        self.center_dev = put(np.asarray(obs_wl, dtype=np.float64))
        self.sigma_dev = put(np.asarray(sig, dtype=np.float64))
        self.wl = self.plan = None          # model grid, windows

    def matches(self, obs_wl, R, device):
        return self.device is device and _same(obs_wl, self.obs) and _same(R, self.R)

    def model_side(self, model_wl):
        if not _same(model_wl, self.wl):
            ok = bool(np.all(np.isfinite(model_wl)) and np.all(model_wl[1:] >= model_wl[:-1]))
            self.wl, self.wl_ok = model_wl.copy(), ok
            self.wl_dev = jax.device_put(np.asarray(model_wl, dtype=np.float64), self.device)
            self.plan = None
        return self.wl_ok

    def windows(self):
        if self.plan is None:
            obs, sig, wl = self.obs, self.sigmas, self.wl
            n_model = wl.size
            lower = np.searchsorted(wl, obs - SIGMA_LIMIT * sig, side="left")
            upper = np.searchsorted(wl, obs + SIGMA_LIMIT * sig, side="right")
            width = upper - lower
            windowed = (width > 0) & (width < n_model)
            idx_all = np.flatnonzero(windowed)
            buckets = []
            if idx_all.size:
                bucket = np.ceil(np.log2(np.maximum(width[idx_all], 32))).astype(int)
                for b in np.unique(bucket):
                    idx = idx_all[bucket == b]
                    n = idx.size
                    npad = -(-n // _PAD_POINTS) * _PAD_POINTS
                    sel = np.concatenate([idx, np.full(npad - n, idx[0])])
                    plan = np.stack([sel, lower[sel], width[sel]]).astype(np.int32)
                    buckets.append((idx, n, int(2 ** b),
                                    jax.device_put(plan, self.device)))
            omitted = (n_model - width) * np.exp(-0.5 * SIGMA_LIMIT ** 2)
            self.plan = (np.flatnonzero(~windowed), buckets, omitted)
        return self.plan


_caches = []          # one per observed region (R-file regions are separate calls)
_MAX_CACHES = 32


def _cache_for(obs_wl, R, device):
    for c in _caches:
        if c.matches(obs_wl, R, device):
            return c
    c = _Cache(obs_wl, R, device)
    _caches.insert(0, c)
    del _caches[_MAX_CACHES:]
    return c


def conv_non_uniform_R(model_flux, model_wl, R, obs_wl, device=None):
    """Drop-in replacement for specops.conv_non_uniform_R."""
    import specops

    model_flux = np.asarray(model_flux)
    model_wl = np.asarray(model_wl)
    R = np.asarray(R)
    obs_wl = np.asarray(obs_wl)
    regular = (model_wl.ndim == 1 and model_wl.size and model_flux.shape == model_wl.shape
               and obs_wl.ndim == 1 and obs_wl.size
               and np.issubdtype(obs_wl.dtype, np.floating)
               and R.shape == obs_wl.shape
               and np.all(np.isfinite(model_flux)))
    if not regular:
        return specops.conv_non_uniform_R(model_flux, model_wl, R, obs_wl)
    _cache = _cache_for(obs_wl, R, device)
    if not (_cache.obs_ok and _cache.model_side(model_wl)):
        return specops.conv_non_uniform_R(model_flux, model_wl, R, obs_wl)

    fallback0, buckets, omitted = _cache.windows()
    out = np.zeros_like(obs_wl)
    fallback = [fallback0]
    if buckets:
        f_dev = jax.device_put(np.asarray(model_flux, dtype=np.float64), _cache.device)
        res = [_window_average(f_dev, _cache.wl_dev, plan, _cache.center_dev,
                               _cache.sigma_dev, W) for _, _, W, plan in buckets]
        res = jax.device_get(res)            # one wait for all buckets
        peak_flux = np.max(np.abs(model_flux.astype(np.result_type(model_flux, float),
                                                    copy=False)))
        for (idx, n, _, _), (flux, total) in zip(buckets, res):
            flux, total = flux[:n], total[:n]
            # same tail check as specops; failures use the whole grid
            good = (peak_flux + np.abs(flux)) * omitted[idx] <= 1e-12 * np.abs(flux) * total
            out[idx[good]] = flux[good]
            fallback.append(idx[~good])
    sigmas = _cache.sigmas
    for i in np.concatenate(fallback):
        out[i], _ = specops._gaussian_average(model_flux, model_wl, obs_wl[i], sigmas[i])
    return out
