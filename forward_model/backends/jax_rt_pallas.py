"""Two-stream radiative transfer as one Pallas (Triton) GPU kernel.

Same calculation as ``jax_kernels.two_stream_upflux`` (gfluxi.f, dsolver.f,
dtridgl.f), in the same order of operations. The XLA version builds
(layers x wavenumbers) and (8 angles x layers x wavenumbers) arrays and
loops over layers with ``lax.scan``, which on a GPU means many large
intermediate arrays and small kernels. Here one GPU thread handles one
wavenumber and walks through the layers itself, in three passes:

1. bottom to top: build the tridiagonal rows of dsolver from the layer
   quantities and eliminate (dtridgl's AS, DS);
2. top to bottom: back-substitute for XK (written over DS);
3. bottom to top: XK1/XK2 per layer and the upward intensity for the 8
   Gauss angles, summed into the flux at the top.

Per-layer quantities are recomputed in each pass instead of stored; only
AS and DS (2 x nlayers rows) go through device memory. The Planck function
at the levels is computed outside, as in the XLA version.

``interpret=True`` runs the kernel through the Pallas interpreter (any
platform; slow), which is how it is tested on CPU.
"""

from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

from . import jax_kernels as K

BLOCK = 128          # wavenumbers per program (one per GPU thread with 4 warps)

# plain floats (np.asarray: this module may first be imported while tracing)
_GX = [float(x) for x in np.asarray(K.GAUSS_X)]
_GW = [float(w) for w in np.asarray(K.GAUSS_W)]
_TWOPI = 2.0 * K.PI_RT


def _layer(B_top, B_bot, tau, w0, cosbar):
    """Per-layer two-stream quantities, written exactly as in two_stream_upflux."""
    one_m = 1.0 - w0 * cosbar
    alpha = jnp.sqrt((1.0 - w0) / one_m)
    lam = alpha * one_m / K.UBARI
    gam = (1.0 - alpha) / (1.0 + alpha)
    term = 0.5 / one_m
    small = tau < 1e-6
    b1 = jnp.where(small, 0.0, (B_bot - B_top) / jnp.where(small, 1.0, tau))
    b0 = jnp.where(small, 0.5 * (B_top + B_bot), B_top)
    cp = b0 + b1 * tau + b1 * term
    cm = b0 + b1 * tau - b1 * term
    cpm1 = b0 + b1 * term
    cmm1 = b0 - b1 * term
    lt = lam * tau
    ep = jnp.where(lt < 35.0, jnp.exp(jnp.minimum(lt, 35.0)), K.EXP35)
    emm = 1.0 / ep
    e1 = ep + gam * emm
    e2 = ep - gam * emm
    e3 = gam * ep + emm
    e4 = gam * ep - emm
    return dict(one_m=one_m, lam=lam, gam=gam, b0=b0, b1=b1, cp=cp, cm=cm,
                cpm1=cpm1, cmm1=cmm1, ep=ep, e1=e1, e2=e2, e3=e3, e4=e4)


def _rows(lo, hi):
    """dsolver rows for the layer pair (n, n+1): (even row 2n+1, odd row 2n+2)."""
    g0, g1 = lo["gam"], hi["gam"]
    even = ((lo["e1"] + lo["e3"]) * (g1 - 1.0),
            (lo["e2"] + lo["e4"]) * (g1 - 1.0),
            2.0 * (1.0 - g1 * g1),
            (g1 - 1.0) * (hi["cpm1"] - lo["cp"]) + (1.0 - g1) * (lo["cm"] - hi["cmm1"]))
    odd = (2.0 * (1.0 - g0 * g0),
           (lo["e1"] - lo["e3"]) * (1.0 + g1),
           (lo["e1"] + lo["e3"]) * (g1 - 1.0),
           lo["e3"] * (hi["cpm1"] - lo["cp"]) + lo["e1"] * (lo["cm"] - hi["cmm1"]))
    return even, odd


def _kernel(B_ref, tau_ref, w0_ref, cb_ref, fup_ref, AS_ref, DS_ref, *, nl, albedo):
    rsf = albedo

    def layer(n):
        return _layer(B_ref[n, :], B_ref[n + 1, :], tau_ref[n, :], w0_ref[n, :],
                      cb_ref[n, :])

    # ---- pass 1: rows from the bottom up, eliminating as dtridgl does ----
    last = layer(nl - 1)
    B_surf = B_ref[nl, :]
    bottom = B_surf + last["b1"] * K.UBARI           # bsurf passed to dsolver
    L = 2 * nl
    a = last["e1"] - rsf * last["e3"]
    b = last["e2"] - rsf * last["e4"]
    d = bottom - last["cp"] + rsf * last["cm"]
    as_n = a / b
    ds_n = d / b
    AS_ref[L - 1, :] = as_n
    DS_ref[L - 1, :] = ds_n

    def step(r, abcd, carry):
        as_next, ds_next = carry
        a, b, c, d = abcd
        x = 1.0 / (b - c * as_next)
        as_k = a * x
        ds_k = (d - c * ds_next) * x
        AS_ref[r, :] = as_k
        DS_ref[r, :] = ds_k
        return as_k, ds_k

    def up_body(i, carry):
        hi, as_ds = carry
        n = nl - 2 - i
        lo = layer(n)
        even, odd = _rows(lo, hi)
        as_ds = step(2 * n + 2, odd, as_ds)
        as_ds = step(2 * n + 1, even, as_ds)
        return lo, as_ds

    first, as_ds = lax.fori_loop(0, nl - 1, up_body, (last, (as_n, ds_n)))
    btop = (1.0 - jnp.exp(-tau_ref[0, :] / K.UBARI)) * B_ref[0, :]
    zero = jnp.zeros_like(btop)
    row0 = (zero, first["gam"] + 1.0, first["gam"] - 1.0, btop - first["cmm1"])
    step(0, row0, as_ds)

    # ---- pass 2: back-substitution from the top, XK written over DS ----
    def down_body(k, xk_prev):
        xk = DS_ref[k, :] - AS_ref[k, :] * xk_prev
        DS_ref[k, :] = xk
        return xk

    lax.fori_loop(1, L, down_body, DS_ref[0, :])

    # ---- pass 3: upward intensities, bottom to top ----
    fpt0 = tuple(_TWOPI * (B_surf + last["b1"] * x) for x in _GX)

    def int_body(i, fpt):
        j = nl - 1 - i
        tau, w0, cosbar = tau_ref[j, :], w0_ref[j, :], cb_ref[j, :]
        q = _layer(B_ref[j, :], B_ref[j + 1, :], tau, w0, cosbar)
        xk_odd = DS_ref[2 * j, :]
        xk_even = DS_ref[2 * j + 1, :]
        xk1 = xk_odd + xk_even
        xk2 = xk_odd - xk_even
        tiny = (xk2 != 0.0) & (jnp.abs(xk2 / xk_odd) < 1e-30)
        xk2 = jnp.where(tiny, 0.0, xk2)
        one_m, lam, b0, b1 = q["one_m"], q["lam"], q["b0"], q["b1"]
        scat = w0 >= 0.01
        alphax = jnp.power(jnp.where(scat, (1.0 - w0) / one_m, 1.0), 0.5)
        g = jnp.where(scat, _TWOPI * w0 * xk1 * (1.0 + cosbar * alphax) / (1.0 + alphax), 0.0)
        h = jnp.where(scat, _TWOPI * w0 * xk2 * (1.0 - cosbar * alphax) / (1.0 + alphax), 0.0)
        alpha1 = jnp.where(scat, _TWOPI * (b0 + b1 * (K.UBARI * w0 * cosbar / one_m)),
                           _TWOPI * b0)
        alpha2 = _TWOPI * b1
        em = jnp.exp(-lam * tau)
        epp = q["ep"]
        out = []
        for u, f in zip(_GX, fpt):
            em2 = jnp.exp(-tau / u)
            em3 = em * em2
            lu = lam * u
            src = ((g / (lu - 1.0)) * (epp * em2 - 1.0)
                   + (h / (lu + 1.0)) * (1.0 - em3)
                   + alpha1 * (1.0 - em2)
                   + alpha2 * (u - (tau + u) * em2))
            out.append(f * em2 + src)
        return tuple(out)

    fpt = lax.fori_loop(0, nl, int_body, fpt0)
    fup = jnp.zeros_like(btop)
    for w, f in zip(_GW, fpt):
        fup = fup + w * f
    fup_ref[:] = fup


@partial(jax.jit, static_argnames=("interpret", "block"))
def two_stream_upflux(wavenum, level_temp, tau, w0, cosbar, albedo=1e-9,
                      interpret=False, block=BLOCK):
    """Drop-in for jax_kernels.two_stream_upflux: (C,) upward flux at the top."""
    nl, C = tau.shape
    B = K.bbplk(wavenum[None, :], level_temp[:, None])          # (nl+1, C)
    pad = (-C) % block
    if pad:
        edge = lambda x: jnp.pad(x, ((0, 0), (0, pad)), mode="edge")
        B, tau, w0, cosbar = edge(B), edge(tau), edge(w0), edge(cosbar)
    Cp = C + pad
    spec = lambda rows: pl.BlockSpec((rows, block), lambda i: (0, i))
    kernel = partial(_kernel, nl=nl, albedo=float(albedo))
    fup, _, _ = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((Cp,), tau.dtype),
                   jax.ShapeDtypeStruct((2 * nl, Cp), tau.dtype),
                   jax.ShapeDtypeStruct((2 * nl, Cp), tau.dtype)),
        grid=(Cp // block,),
        in_specs=[spec(nl + 1), spec(nl), spec(nl), spec(nl)],
        out_specs=(pl.BlockSpec((block,), lambda i: (i,)), spec(2 * nl), spec(2 * nl)),
        interpret=interpret,
        # Ask for the Triton backend explicitly: without compiler params some
        # JAX versions (e.g. 0.10.2) default to Mosaic GPU and, if that is
        # not available, fail with "Cannot lower pallas_call on platform: gpu"
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=1),
        name="brewster_two_stream",
    )(B, tau, w0, cosbar)
    return fup[:C]
