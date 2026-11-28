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

Only the default arguments of rot_int_cmj are covered (eps=0.6, nr=10,
ntheta=100, no differential rotation), which is how specops.proc_spec
calls it.
"""

from __future__ import annotations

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


def rot_int_cmj(w, s, vsini, eps=0.6, nr=10, ntheta=100, dif=0.0):
    """Drop-in for rotBroadInt.rot_int_cmj (default eps/nr/ntheta, dif=0)."""
    if dif != 0 or eps != 0.6 or nr != 10 or ntheta != 100:
        import rotBroadInt
        return rotBroadInt.rot_int_cmj(w, s, vsini, eps, nr, ntheta, dif)
    r, sinth, area, tarea = disk_geometry(eps, nr, ntheta)
    out = _broaden(jnp.asarray(w, dtype=jnp.float64), jnp.asarray(s, dtype=jnp.float64),
                   jnp.float64(vsini), r, sinth, area, tarea)
    return np.asarray(out)
