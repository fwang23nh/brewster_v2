"""H2- free-free cross-section (Bell 1980), as in tristan.f ``opa_tab_h2mff``.

The Fortran routine evaluates a bicubic spline fit to Bell's table, stored as
piecewise polynomials. The same polynomials (``data/h2minus_ff_pp.npz``,
written by ``tools/make_h2minus_table.py``) are evaluated here, with the
same cell search, edge clamping and out-of-range scaling (Gould 1985).

Units: returns cm^4/dyn, as the Fortran.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).resolve().parent / "data" / "h2minus_ff_pp.npz"
M = 4  # spline order in x and y


@lru_cache(maxsize=1)
def table():
    """(x, y, xr, yr, s) with s shaped (nry-1, nrx-1, my, mx)."""
    z = np.load(_DATA)
    x, y, xr, yr, s = (z[k] for k in ("x", "y", "xr", "yr", "s"))
    # Fortran block for cell (lx, ly): s(M*(M*((nrx-1)*(ly-1)+lx-1)+iy-1)+k),
    # iy = power-of-y slot (highest first), k = power-of-x slot (highest first)
    s = s.reshape(yr.size - 1, xr.size - 1, M, M)
    return x, y, xr, yr, s


def _cell(v, knots, xp):
    """slinf: index l (0-based) with knots[l] <= v < knots[l+1], clipped."""
    n = knots.shape[0]
    l = xp.searchsorted(knots, v, side="right") - 1
    return xp.clip(l, 0, n - 2)


def _evaluate(t, sigma, xp, tab):
    x, y, xr, yr, s = tab
    sigma = xp.asarray(sigma)
    t = xp.asarray(t)
    xl = xp.where(sigma == 0.0, x[0], -1e8 / xp.where(sigma == 0.0, 1.0, sigma))
    yl = 5040.4 / t
    # outside the x range the table is evaluated at the edge and rescaled
    xe = xp.clip(xl, x[0], x[-1])
    scale = xp.where(xl < x[0], (xl / x[0]) ** 2,
                     xp.where(xl > x[-1], xl / x[-1], 1.0))
    # pp2d clamps y to the table edge
    ye = xp.clip(yl, y[0], y[-1])
    lx = _cell(xe, xr, xp)
    ly = _cell(ye, yr, xp)
    dx = xe - xr[lx]
    dy = ye - yr[ly]
    c = s[ly, lx]                       # (..., M(iy), M(k))
    # Horner in x for each y-slot, then Horner in y (highest power first)
    ax = c[..., 0]
    for k in range(1, M):
        ax = ax * dx[..., None] + c[..., k]
    f = ax[..., 0]
    for iy in range(1, M):
        f = f * dy + ax[..., iy]
    return f * scale * 1e-26


def h2minus_ff_numpy(t, sigma):
    """NumPy evaluation (reference / host use)."""
    t, sigma = np.broadcast_arrays(np.asarray(t, float), np.asarray(sigma, float))
    return _evaluate(t, sigma, np, table())


def h2minus_ff_jax(t, sigma, tab):
    """JAX evaluation; ``tab`` is ``device_table()``."""
    import jax.numpy as jnp
    return _evaluate(t, sigma, jnp, tab)


def device_table():
    import jax.numpy as jnp
    return tuple(jnp.asarray(a) for a in table())
