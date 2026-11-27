"""Instrumental convolution (specops.conv_non_uniform_R) in JAX.

Same algorithm as ``specops.conv_non_uniform_R``: each observed point is a
Gaussian average (FWHM = wl / R) of the model over a +-10 sigma window,
with the same tail check and the same whole-grid fallback (done on the
host, with the original code, for the rare points that need it).

Window bounds are found on the host (np.searchsorted, cheap); the weighted
sums run on the device. Points are grouped by window length into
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
def _window_average(flux, wl, lower, width, center, sigma, W):
    cols = jnp.arange(W)
    j = jnp.minimum(lower[:, None] + cols[None, :], wl.shape[0] - 1)
    inside = cols[None, :] < width[:, None]
    weights = jnp.where(inside,
                        jnp.exp(-((wl[j] - center[:, None]) ** 2)
                                / (2 * sigma[:, None] ** 2)), 0.0)
    total = jnp.sum(weights, axis=1)
    out = jnp.sum(flux[j] * (weights / total[:, None]), axis=1)
    return out, total


def conv_non_uniform_R(model_flux, model_wl, R, obs_wl, device=None):
    """Drop-in replacement for specops.conv_non_uniform_R."""
    import specops

    model_flux = np.asarray(model_flux)
    model_wl = np.asarray(model_wl)
    R = np.asarray(R)
    obs_wl = np.asarray(obs_wl)
    n_model = model_wl.size
    regular = (model_wl.ndim == 1 and model_wl.size and model_flux.shape == model_wl.shape
               and obs_wl.ndim == 1 and np.issubdtype(obs_wl.dtype, np.floating)
               and R.shape == obs_wl.shape
               and np.all(np.isfinite(model_wl)) and np.all(model_wl[1:] >= model_wl[:-1])
               and np.all(np.isfinite(model_flux))
               and np.all(np.isfinite(obs_wl)) and np.all(obs_wl > 0)
               and np.all(np.isfinite(R)) and np.all(R > 0))
    if not regular or obs_wl.size == 0:
        return specops.conv_non_uniform_R(model_flux, model_wl, R, obs_wl)

    out = np.zeros_like(obs_wl)
    sigmas = (obs_wl / R) / 2.355
    lower = np.searchsorted(model_wl, obs_wl - SIGMA_LIMIT * sigmas, side="left")
    upper = np.searchsorted(model_wl, obs_wl + SIGMA_LIMIT * sigmas, side="right")
    width = upper - lower
    peak_flux = np.max(np.abs(model_flux.astype(np.result_type(model_flux, float), copy=False)))
    tail_weight = np.exp(-0.5 * SIGMA_LIMIT ** 2)

    windowed = (width > 0) & (width < n_model)
    fallback = [np.flatnonzero(~windowed)]
    idx_all = np.flatnonzero(windowed)
    if idx_all.size:
        put = partial(jax.device_put, device=device)
        f_dev = put(np.asarray(model_flux, dtype=np.float64))
        wl_dev = put(np.asarray(model_wl, dtype=np.float64))
        bucket = np.ceil(np.log2(np.maximum(width[idx_all], 32))).astype(int)
        pending = []
        for b in np.unique(bucket):
            idx = idx_all[bucket == b]
            n = idx.size
            npad = -(-n // _PAD_POINTS) * _PAD_POINTS
            sel = np.concatenate([idx, np.full(npad - n, idx[0])])
            res = _window_average(f_dev, wl_dev, put(lower[sel]), put(width[sel]),
                                  put(obs_wl[sel]), put(sigmas[sel]), int(2 ** b))
            pending.append((idx, n, res))
        for idx, n, (flux, total) in pending:
            flux = np.asarray(flux)[:n]
            total = np.asarray(total)[:n]
            # same tail check as specops; failures use the whole grid
            omitted = (n_model - width[idx]) * tail_weight
            good = (peak_flux + np.abs(flux)) * omitted <= 1e-12 * np.abs(flux) * total
            out[idx[good]] = flux[good]
            fallback.append(idx[~good])
    for i in np.concatenate(fallback):
        sigma = (obs_wl[i] / R[i]) / 2.355
        out[i], _ = specops._gaussian_average(model_flux, model_wl, obs_wl[i], sigma)
    return out
