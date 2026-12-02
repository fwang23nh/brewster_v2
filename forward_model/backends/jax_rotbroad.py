"""Rotational broadening (rotBroadInt.rot_int_cmj) in JAX.

``rot_int_cmj`` integrates over the projected disk: 10 rings x int(100 r)
azimuthal bins = 500 Doppler-shifted copies of the spectrum, each an
``np.interp`` over the whole model grid, added up with limb-darkened area
weights. At R30K over 2.85-5.17 um that is ~64 ms per likelihood on a CPU,
more than the GPU forward model.

Here the geometry (ring radius x sin(theta) and the area of each bin, which
do not depend on vsini) is computed once on the host, exactly as in
rot_int_cmj, and the shifted interpolations run on the device in a few
batches. Same result to rounding (~1e-15 relative); only the order of the
final sum differs.

On grids that are uniform in log wavelength (constant R, as Brewster's
line lists are) a Doppler shift moves every point by the same fractional
number of cells. For such grids (checked on every call: d ln(lambda)
constant to 0.1%; linearly spaced grids are not) the interpolation starts
from that offset and corrects it by up to 2 cells against the actual grid
instead of a binary search, which made the
broadening the largest GPU cost per likelihood (W0415 R30K run). Each call
checks that every point was bracketed correctly and otherwise falls back to
jnp.interp, so any grid gives the right answer
($BREWSTER_JAX_ROTBROAD_FAST=0 always uses jnp.interp).

Only the default arguments of rot_int_cmj are covered (eps=0.6, nr=10,
ntheta=100, no differential rotation), which is how specops.proc_spec
calls it.
"""

from __future__ import annotations

import os
from functools import lru_cache, partial

import numpy as np

from . import jax_backend  # noqa: F401  (switches on 64-bit mode)
import jax
import jax.numpy as jnp
from jax import lax

C_KMS = 2.9979e5          # as in rot_int_cmj
_GROUP = 100              # shifted copies per batch


@lru_cache(maxsize=8)
def disk_geometry(eps=0.6, nr=10, ntheta=100):
    """(r, sin(theta), area) per disk bin and the total area, in the order
    and arithmetic of rot_int_cmj, padded to a multiple of _GROUP with
    zero-area bins."""
    r_l, s_l, a_l = [], [], []
    tarea = 0.0
    dr = 1. / nr
    for j in range(0, nr):
        r = dr / 2.0 + j * dr
        nth = int(ntheta * r)
        area = ((r + dr / 2.0)**2 - (r - dr / 2.0)**2) / nth * (1.0 - eps + eps * np.cos(np.arcsin(r)))
        for k in range(0, nth):
            th = np.pi / nth + k * 2.0 * np.pi / nth
            r_l.append(r)
            s_l.append(np.sin(th))
            a_l.append(area)
            tarea += area
    n = len(r_l)
    pad = (-n) % _GROUP
    r_a = np.array(r_l + [0.0] * pad)
    s_a = np.array(s_l + [0.0] * pad)
    a_a = np.array(a_l + [0.0] * pad)
    return r_a, s_a, a_a, tarea


def _interp_shifted(w, s, x, f):
    """np.interp(x[g], w, s) for each row g, where x[g] = w + w*f[g] is a
    small Doppler shift of an (almost) log-uniform grid w.

    On such a grid the shift is the same fractional number of cells
    everywhere, so the bracketing cell is found from that offset and then
    corrected by up to 2 cells against the actual grid (no binary search).
    Then np.interp's own formula, slope*(x - w[j]) + s[j], and its edge
    values. Returns the values and whether every point was bracketed
    correctly (if not, the caller uses jnp.interp)."""
    n = w.shape[0]
    dlnw = (jnp.log(w[-1]) - jnp.log(w[0])) / (n - 1)
    d0 = jnp.floor(jnp.log1p(f) / dlnw).astype(jnp.int32)          # (G,)
    j = jnp.clip(jnp.arange(n, dtype=jnp.int32)[None, :] + d0[:, None], 0, n - 2)
    for _ in range(2):
        j = jnp.where((x < w[j]) & (j > 0), j - 1, j)
        j = jnp.where((x >= w[j + 1]) & (j < n - 2), j + 1, j)
    wj, wj1, sj, sj1 = w[j], w[j + 1], s[j], s[j + 1]
    slope = (sj1 - sj) / (wj1 - wj)
    val = slope * (x - wj) + sj
    val = jnp.where(x < w[0], s[0], jnp.where(x >= w[-1], s[-1], val))
    inside = (x >= w[0]) & (x < w[-1])
    ok = jnp.all(~inside | ((wj <= x) & (x < wj1)))
    return val, ok


@jax.jit
def _broaden_fast(w, s, vsini, r, sinth, area, tarea):
    G = _GROUP
    groups = (r.reshape(-1, G), sinth.reshape(-1, G), area.reshape(-1, G))

    def body(carry, grp):
        acc, ok = carry
        rg, sg, ag = grp
        vl = rg * vsini * sg                                  # (G,) as in rot_int_cmj
        x = w[None, :] + w[None, :] * vl[:, None] / C_KMS     # (G, n)
        shifted, ok_g = _interp_shifted(w, s, x, vl / C_KMS)
        return (acc + jnp.sum(ag[:, None] * shifted, axis=0), ok & ok_g), None

    (ns, ok), _ = lax.scan(body, (jnp.zeros_like(s), jnp.bool_(True)), groups)
    return ns / tarea, ok


@jax.jit
def _broaden(w, s, vsini, r, sinth, area, tarea):
    G = _GROUP
    groups = (r.reshape(-1, G), sinth.reshape(-1, G), area.reshape(-1, G))

    def body(acc, grp):
        rg, sg, ag = grp
        vl = rg * vsini * sg                                  # (G,) as in rot_int_cmj
        x = w[None, :] + w[None, :] * vl[:, None] / C_KMS     # (G, n)
        shifted = jax.vmap(lambda xi: jnp.interp(xi, w, s))(x)
        return acc + jnp.sum(ag[:, None] * shifted, axis=0), None

    ns, _ = lax.scan(body, jnp.zeros_like(s), groups)
    return ns / tarea


LOG_UNIFORM_TOL = 1e-3


def is_log_uniform(w, tol=LOG_UNIFORM_TOL):
    """True if the grid is uniform in log wavelength (constant R) to within a
    relative ``tol`` in d(ln w) -- the grids the constant-offset
    interpolation is meant for. Linearly spaced grids (constant d lambda or
    d wavenumber) are not, and use the general interpolation."""
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1 or w.size < 3 or not np.all(w > 0):
        return False
    d = np.diff(np.log(w))
    m = d.mean()
    return bool(m > 0 and np.max(np.abs(d / m - 1.0)) <= tol)


def rot_int_cmj(w, s, vsini, eps=0.6, nr=10, ntheta=100, dif=0.0):
    """Drop-in for rotBroadInt.rot_int_cmj (default eps/nr/ntheta, dif=0)."""
    if dif != 0 or eps != 0.6 or nr != 10 or ntheta != 100:
        import rotBroadInt
        return rotBroadInt.rot_int_cmj(w, s, vsini, eps, nr, ntheta, dif)
    r, sinth, area, tarea = disk_geometry(eps, nr, ntheta)
    wj = jnp.asarray(w, dtype=jnp.float64)
    sj = jnp.asarray(s, dtype=jnp.float64)
    args = (wj, sj, jnp.float64(vsini), r, sinth, area, tarea)
    # constant-offset interpolation only on log-uniform (constant-R) grids;
    # it still checks every point and falls back if one isn't bracketed
    if os.environ.get("BREWSTER_JAX_ROTBROAD_FAST", "1") != "0" and is_log_uniform(w):
        out, ok = _broaden_fast(*args)
        if bool(ok):
            return np.asarray(out)
    return np.asarray(_broaden(*args))
