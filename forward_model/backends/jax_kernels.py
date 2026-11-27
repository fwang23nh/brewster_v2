"""JAX kernels for the wavenumber-dependent part of the forward model.

Each function works on one chunk of the working wavenumber grid (shape
``(C,)``) and mirrors the Fortran routine named in its docstring. The whole
chunk pipeline is in :func:`chunk_spectrum`; the backend maps it over chunks
chunk by chunk, so only one chunk's working arrays exist at a time.

Requires 64-bit mode (``jax.config.update("jax_enable_x64", True)``), set by
``jax_backend`` on import.
"""

from __future__ import annotations

import os
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from . import h2minus

def _env_int(name, default):
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


# Unroll factor for the sequential loops over layers in the radiative
# transfer (lax.scan). On a GPU each scan step otherwise runs as its own
# small kernels; unrolling lets XLA fuse several layers per kernel. Read at
# trace time, so set $BREWSTER_JAX_UNROLL (or this attribute) before the
# first call. Results do not depend on it.
SCAN_UNROLL = _env_int("BREWSTER_JAX_UNROLL", 1)

# gfluxi.f
UBARI = 0.5
GAUSS_X = jnp.array([0.0446339553, 0.1443662570, 0.2868247571, 0.4548133152,
                     0.6280678354, 0.7856915206, 0.9086763921, 0.9822200849])
GAUSS_W = jnp.array([0.0032951914, 0.0178429027, 0.0454393195, 0.0791995995,
                     0.1060473594, 0.1125057995, 0.0911190236, 0.0445508044])
PI_RT = 3.14159265358979323846
EXP35 = 1.5860134523134308e15        # exp(35)

# phys_const / get_ray
PI = 3.14159274
KBOLT_CGS = 1.38064853e-16
CFRAY = 32.0 * PI ** 3 * 1.0e21 / (3.0 * 2.687e19)
XN0 = 2.687e19
DPOL = (1.022, 1.0, 1.0)
GNU = ((1.355e-4, 1.235e-6), (3.469e-5, 8.139e-8), (4.318e-4, 3.408e-6))
LAMBDA_BF_LIMIT = 1.6419999599456787  # the single-precision literal 1.642


def bbplk(wavenum, T):
    """gfluxi.f bbplk: Planck function, W m^-2 um^-1 sr^-1 style units."""
    c = 299792458.0
    kb = 1.38064852e-23
    h = 6.62607004e-34
    wl = 1.0e-6 * (1.0e4 / wavenum)
    return 1.0e-6 * ((2.0 * h * c ** 2) / wl ** 5) / (jnp.exp(h * c / (wl * kb * T)) - 1.0)


# ---------------------------------------------------------------------------
# Gas opacities
# ---------------------------------------------------------------------------

def line_opacity(K_a, K_b, K_c, fac, colfac):
    """gas_opacity::line_mixer for all layers.

    K_* : (nl, ngas, C) float32 log10 cross-sections at the bracketing temps.
    fac : (nl,)   colfac : (ngas, nl)
    """
    ka = K_a.astype(jnp.float64)
    kb = K_b.astype(jnp.float64)
    kc = K_c.astype(jnp.float64)
    logk = (ka - kb) * fac[:, None, None] + kc
    xs = jnp.power(10.0, logk)                              # (nl, ngas, C)
    return jnp.sum(colfac.T[:, :, None] * xs, axis=1)       # (nl, C)


def cia_opacity(cia_chunk, t1, t2, fac32, amp, fH2, fHe, fH, vmr_ch4, has_ch4):
    """gas_opacity::get_cia. cia_chunk: (4, nciatemps, C) float32."""
    lo = cia_chunk[:, t1, :]                                # (4, nl, C)
    hi = cia_chunk[:, t2, :]
    f = fac32[None, :, None]
    k = jnp.power(jnp.float32(10.0), (hi - lo) * f + lo)     # float32, as Fortran
    k = k.astype(jnp.float64)
    h2h2, h2he, h2h, h2ch4 = k[0], k[1], k[2], k[3]
    with_ch4 = ((fH2[:, None] * h2h2) + (fHe[:, None] * h2he)
                + (fH[:, None] * h2h) + (vmr_ch4[:, None] * h2ch4))
    no_ch4 = ((fH2[:, None] * h2h2) + (fH[:, None] * h2h) + (fHe[:, None] * h2he))
    return amp[:, None] * jnp.where(has_ch4, with_ch4, no_ch4)


def rayleigh_opacity(wavenum, cold, gasss, ng):
    """gas_opacity::get_ray. gasss: (3, nl); ng: 2 or 3 (traced)."""
    wa = 1.0e4 / wavenum
    taur = jnp.zeros((cold.size, wavenum.size))
    for nn in range(3):
        tec = CFRAY * (DPOL[nn] / wa ** 4) * (GNU[nn][0] + GNU[nn][1] / wa ** 2) ** 2
        add = cold[:, None] * gasss[nn][:, None] * tec[None, :] * 1.0e-5 / XN0
        taur = taur + jnp.where(nn < ng, add, 0.0)
    return taur


def _hmbf(sigma):
    """tristan.f opa_hmbf (John 1988)."""
    coeff = (152.519, 49.534, -118.858, 92.536, -34.194, 4.982)
    lambda0 = 1.6419
    ok = sigma > 1.0e4 / lambda0
    lam = 1.0e4 / sigma
    x = jnp.sqrt(jnp.where(ok, 1.0 / lam - 1.0 / lambda0, 0.0))
    f = jnp.zeros_like(sigma)
    for c in coeff[::-1]:
        f = f * x + c
    return jnp.where(ok, (lam * x) ** 3 * f * 1.0e-18, 0.0)


_AJ1 = (0.0, 2483.346, -3449.889, 2200.040, -696.271, 88.283)
_BJ1 = (0.0, 285.827, -1158.382, 2427.719, -1841.400, 444.517)
_CJ1 = (0.0, -2054.291, 8746.523, -13651.105, 8624.970, -1863.864)
_DJ1 = (0.0, 2827.776, -11485.632, 16755.524, -10051.530, 2095.288)
_EJ1 = (0.0, -1341.537, 5303.609, -7510.494, 4400.067, -901.788)
_FJ1 = (0.0, 208.952, -812.939, 1132.738, -655.020, 132.985)
_AJ2 = (518.1021, 473.2636, -482.2089, 115.5291, 0.0, 0.0)
_BJ2 = (-734.8666, 1443.4137, -737.1616, 169.6374, 0.0, 0.0)
_CJ2 = (1021.1775, -1977.3395, 1096.8827, -245.649, 0.0, 0.0)
_DJ2 = (-479.0721, 922.3575, -521.1341, 114.243, 0.0, 0.0)
_EJ2 = (93.1373, -178.9275, 101.7963, -21.9972, 0.0, 0.0)
_FJ2 = (-6.4285, 12.3600, -7.0571, 1.5097, 0.0, 0.0)


def _hmff(sigma, t):
    """tristan.f opa_hmff (Bell & Berrington 1987). sigma (C,), t (nl,)."""
    al = 1.0e4 / sigma
    long = al > 0.3645
    al2 = jnp.maximum(al, 0.1823)
    tcoeff = 5040.0 / t
    sff = jnp.zeros((t.size, sigma.size))
    for k in range(6):
        h1 = 1.0e-29 * (al * al * _AJ1[k] + _BJ1[k] + (_CJ1[k] + (_DJ1[k]
               + (_EJ1[k] + _FJ1[k] / al) / al) / al) / al)
        h2 = 1.0e-29 * (al2 * al2 * _AJ2[k] + _BJ2[k] + (_CJ2[k] + (_DJ2[k]
               + (_EJ2[k] + _FJ2[k] / al2) / al2) / al2) / al2)
        hj = jnp.where(long, h1, h2)
        sff = sff + tcoeff[:, None] ** ((k + 2.0) / 2.0) * hj[None, :]
    sff = sff * 1.380658e-16 * t[:, None]
    skip = (t[:, None] < 800.0) | (al[None, :] > 20.0)
    return jnp.where(skip, 0.0, sff)


def hmbff_opacity(wavenum, temp, press, fH2, fH, fe, fHmin, colden, h2m_table):
    """gas_opacity::get_hmbff (with the tauhmbf reset fix)."""
    wavelen = 1.0e4 / wavenum
    sbf = _hmbf(wavenum)
    tau_bf = jnp.where(wavelen[None, :] < LAMBDA_BF_LIMIT,
                       sbf[None, :] * fHmin[:, None] * colden[:, None], 0.0)
    sff = _hmff(wavenum, temp)
    tau_ff = (press[:, None] * 1.0e6 * fH[:, None] * fe[:, None] * sff
              * colden[:, None] / (temp[:, None] * KBOLT_CGS))
    h2min = h2minus.h2minus_ff_jax(temp[:, None], wavenum[None, :], h2m_table)
    tau_h2 = (press[:, None] * 1.0e6 * fH2[:, None] * fe[:, None] * h2min
              * colden[:, None])
    tot = tau_h2 + tau_bf + tau_ff
    return jnp.where((temp > 600.0)[:, None], tot, 0.0)


# ---------------------------------------------------------------------------
# Clouds: rebin from the Mie grid (end of clouds_mod::cloudcalcs)
# ---------------------------------------------------------------------------

def cloud_rebin(ext, scat, cqs, cloudy, w1, w2, f):
    """ext/scat/cqs: (npatch, nl, nmie) -> (npatch, nl, C) ext, scat, gg."""
    def lin(a):
        a1 = a[:, :, w1]
        return (a[:, :, w2] - a1) * f + a1
    e = lin(ext)
    s = lin(scat)
    q = lin(cqs)
    s_ok = s >= 1e-50
    gg = jnp.where(s_ok, q / jnp.where(s_ok, s, 1.0), 0.0)
    s = jnp.where(s_ok, s, 0.0)
    e = jnp.where(e < 1e-50, 0.0, e)
    cl = cloudy[:, None, None]
    return jnp.where(cl, e, 0.0), jnp.where(cl, s, 0.0), jnp.where(cl, gg, 0.0)


# ---------------------------------------------------------------------------
# Two-stream radiative transfer (gfluxi.f, dsolver.f, dtridgl.f)
# ---------------------------------------------------------------------------

def _dtridgl(AF, BF, CF, DF):
    """Solve A x(i-1) + B x(i) + C x(i+1) = D along axis 0."""
    as_last = AF[-1] / BF[-1]
    ds_last = DF[-1] / BF[-1]

    def back(carry, abcd):
        as_next, ds_next = carry
        a, b, c, d = abcd
        x = 1.0 / (b - c * as_next)
        as_k = a * x
        ds_k = (d - c * ds_next) * x
        return (as_k, ds_k), (as_k, ds_k)

    _, (AS_rest, DS_rest) = lax.scan(back, (as_last, ds_last),
                                     (AF[:-1], BF[:-1], CF[:-1], DF[:-1]),
                                     reverse=True, unroll=SCAN_UNROLL)
    AS = jnp.concatenate([AS_rest, as_last[None]])
    DS = jnp.concatenate([DS_rest, ds_last[None]])

    def fwd(xk_prev, asds):
        a, d = asds
        xk = d - a * xk_prev
        return xk, xk

    _, XK_rest = lax.scan(fwd, DS[0], (AS[1:], DS[1:]), unroll=SCAN_UNROLL)
    return jnp.concatenate([DS[0][None], XK_rest])


def _dsolver(gam, cp, cm, cpm1, cmm1, e1, e2, e3, e4, btop, bsurf, rsf):
    """dsolver.f: coefficients XK1, XK2 of the two-stream solution."""
    nl = gam.shape[0]
    g = gam
    # even Fortran rows I = 2, 4, ..., L-2  (N = 1..nl-1)
    af_e = (e1[:-1] + e3[:-1]) * (g[1:] - 1.0)
    bf_e = (e2[:-1] + e4[:-1]) * (g[1:] - 1.0)
    cf_e = 2.0 * (1.0 - g[1:] * g[1:])
    df_e = (g[1:] - 1.0) * (cpm1[1:] - cp[:-1]) + (1.0 - g[1:]) * (cm[:-1] - cmm1[1:])
    # odd Fortran rows I = 3, 5, ..., L-1  (N = 1..nl-1)
    af_o = 2.0 * (1.0 - g[:-1] * g[:-1])
    bf_o = (e1[:-1] - e3[:-1]) * (1.0 + g[1:])
    cf_o = (e1[:-1] + e3[:-1]) * (g[1:] - 1.0)
    df_o = e3[:-1] * (cpm1[1:] - cp[:-1]) + e1[:-1] * (cm[:-1] - cmm1[1:])

    def interleave(first, even, odd, last):
        mid = jnp.stack([even, odd], axis=1).reshape((2 * (nl - 1),) + even.shape[1:])
        return jnp.concatenate([first[None], mid, last[None]])

    zero = jnp.zeros_like(g[0])
    AF = interleave(zero, af_e, af_o, e1[-1] - rsf * e3[-1])
    BF = interleave(g[0] + 1.0, bf_e, bf_o, e2[-1] - rsf * e4[-1])
    CF = interleave(g[0] - 1.0, cf_e, cf_o, zero)
    DF = interleave(btop - cmm1[0], df_e, df_o, bsurf - cp[-1] + rsf * cm[-1])
    XK = _dtridgl(AF, BF, CF, DF)
    xk_odd = XK[0::2]          # Fortran XK(2N-1)
    xk_even = XK[1::2]         # Fortran XK(2N)
    xk1 = xk_odd + xk_even
    xk2 = xk_odd - xk_even
    tiny = (xk2 != 0.0) & (jnp.abs(xk2 / xk_odd) < 1e-30)
    xk2 = jnp.where(tiny, 0.0, xk2)
    return xk1, xk2


def two_stream_upflux(wavenum, level_temp, tau, w0, cosbar, albedo=1e-9):
    """gfluxi.f: upward flux at the top of the atmosphere.

    wavenum (C,), level_temp (nl+1,), tau/w0/cosbar (nl, C) -> (C,)
    """
    B = bbplk(wavenum[None, :], level_temp[:, None])        # (nl+1, C)
    one_m = 1.0 - w0 * cosbar
    alpha = jnp.sqrt((1.0 - w0) / one_m)
    lam = alpha * one_m / UBARI
    gam = (1.0 - alpha) / (1.0 + alpha)
    term = 0.5 / one_m
    small = tau < 1e-6
    b1 = jnp.where(small, 0.0, (B[1:] - B[:-1]) / jnp.where(small, 1.0, tau))
    b0 = jnp.where(small, 0.5 * (B[:-1] + B[1:]), B[:-1])
    cp = b0 + b1 * tau + b1 * term
    cm = b0 + b1 * tau - b1 * term
    cpm1 = b0 + b1 * term
    cmm1 = b0 - b1 * term
    lt = lam * tau
    ep = jnp.where(lt < 35.0, jnp.exp(jnp.minimum(lt, 35.0)), EXP35)
    emm = 1.0 / ep
    e1 = ep + gam * emm
    e2 = ep - gam * emm
    e3 = gam * ep + emm
    e4 = gam * ep - emm
    btop = (1.0 - jnp.exp(-tau[0] / UBARI)) * B[0]
    bsurf = B[-1]
    bottom = bsurf + b1[-1] * UBARI
    xk1, xk2 = _dsolver(gam, cp, cm, cpm1, cmm1, e1, e2, e3, e4, btop, bottom, albedo)

    scat = w0 >= 0.01
    alphax = jnp.power(jnp.where(scat, (1.0 - w0) / one_m, 1.0), 0.5)
    twopi = 2.0 * PI_RT
    g = jnp.where(scat, twopi * w0 * xk1 * (1.0 + cosbar * alphax) / (1.0 + alphax), 0.0)
    h = jnp.where(scat, twopi * w0 * xk2 * (1.0 - cosbar * alphax) / (1.0 + alphax), 0.0)
    alpha1 = jnp.where(scat, twopi * (b0 + b1 * (UBARI * w0 * cosbar / one_m)),
                       twopi * b0)
    alpha2 = twopi * b1
    em = jnp.exp(-lam * tau)
    epp = ep

    u = GAUSS_X[:, None, None]                               # (8, 1, 1)
    em2 = jnp.exp(-tau[None] / u)                            # (8, nl, C)
    em3 = em[None] * em2
    lu = lam[None] * u
    src = ((g[None] / (lu - 1.0)) * (epp[None] * em2 - 1.0)
           + (h[None] / (lu + 1.0)) * (1.0 - em3)
           + alpha1[None] * (1.0 - em2)
           + alpha2[None] * (u - (tau[None] + u) * em2))
    fpt_bottom = twopi * (bsurf[None, :] + b1[-1][None, :] * GAUSS_X[:, None])

    def up(fpt, j):
        e2j, sj = j
        f = fpt * e2j + sj
        return f, None

    fpt_top, _ = lax.scan(up, fpt_bottom,
                          (jnp.moveaxis(em2, 1, 0), jnp.moveaxis(src, 1, 0)),
                          reverse=True, unroll=SCAN_UNROLL)  # (8, C)
    fup = jnp.zeros_like(wavenum)
    for ng in range(8):
        fup = fup + GAUSS_W[ng] * fpt_top[ng]
    return fup


# ---------------------------------------------------------------------------
# Diagnostics (setup_RT_mod)
# ---------------------------------------------------------------------------

def photosphere(tau_x, p_top, dp):
    """Pressure where the cumulative tau_x first exceeds 1 (0 if never)."""
    cum = jnp.cumsum(tau_x, axis=0)
    hit = cum > 1.0
    first = jnp.argmax(hit, axis=0)
    found = jnp.any(hit, axis=0)
    idx = first[None, :]
    tx = jnp.take_along_axis(tau_x, idx, axis=0)[0]
    tau2 = jnp.take_along_axis(cum, idx, axis=0)[0]
    tau1 = tau2 - tx
    val = p_top[first] + (1.0 - tau1) * dp[first] / tx
    return jnp.where(found, val, 0.0)


def contribution_function(wavenum, temp, ext):
    """cfunc(l, w) = B(T_l) * dtau_l / exp(tau to bottom of layer l)."""
    cum = jnp.cumsum(ext, axis=0)
    return bbplk(wavenum[None, :], temp[:, None]) * ext / jnp.exp(cum)


# ---------------------------------------------------------------------------
# One chunk, all stages
# ---------------------------------------------------------------------------

def chunk_spectrum(wn, LL, CIA, rb1, rb2, rbf, p, h2m, gnostics, diag, do_bff,
                   rt="xla"):
    """Spectrum and diagnostics for one chunk of wavenumbers.

    wn (C,), LL (npress, ntemps, ngas, C) float32, CIA (4, nciatemps, C),
    rb1/rb2/rbf (C,) Mie rebinning; ``p`` is a dict of per-call arrays from
    jax_prep (layers, brackets, Mie-grid cloud opacities, patch covers).
    ``rt`` picks the two-stream solver: "xla" (two_stream_upflux here),
    "pallas" (the single GPU kernel in jax_rt_pallas) or "pallas_interpret"
    (that kernel through the Pallas interpreter, for testing on CPU).
    """
    if rt == "xla":
        upflux = two_stream_upflux
    else:
        from . import jax_rt_pallas
        upflux = partial(jax_rt_pallas.two_stream_upflux,
                         interpret=(rt == "pallas_interpret"))
    li = jnp.arange(p["temp"].shape[0])
    lines = line_opacity(LL[li, p["la"]], LL[li, p["lb"]], LL[li, p["lc"]],
                         p["lfac"], p["colfac"])
    cia = cia_opacity(CIA, p["ct1"], p["ct2"], p["cfac"], p["camp"], p["fH2"],
                      p["fHe"], p["fH"], p["vmr_ch4"], p["has_ch4"])
    rayl = rayleigh_opacity(wn, p["cold"], p["gasss"], p["ng"])
    if do_bff:
        hmbff = hmbff_opacity(wn, p["temp"], p["press"], p["fH2"], p["fH"],
                              p["fe"], p["fHmin"], p["cold"], h2m)
    else:
        hmbff = jnp.zeros_like(lines)
    cext, cscat, cgg = cloud_rebin(p["mie_ext"], p["mie_scat"], p["mie_cqs"],
                                   p["cloudy"], rb1, rb2, rbf)

    gas = ((lines + cia) + rayl) + hmbff
    npatch = cext.shape[0]
    spectrum = jnp.zeros_like(wn)
    out = {}
    clp, olp, cfs = [], [], []
    for ip in range(npatch):
        ext = (((cext[ip] + lines) + cia) + rayl) + hmbff
        scat = cscat[ip] + rayl
        w0 = scat / ext
        cosbar = jnp.where(p["cloudy"][ip], cgg[ip], 0.0)
        fup = upflux(wn, p["level_temp"], ext, w0, cosbar)
        spectrum = spectrum + fup * p["cover"][ip]
        if gnostics:
            clp.append(photosphere(cext[ip], p["p_top"], p["dp"]))
            olp.append(photosphere(gas, p["p_top"], p["dp"]))
            cfs.append(contribution_function(wn, p["temp"], ext).T)   # (C, nl)
    out["flux"] = spectrum * p["R2D2"]
    if gnostics:
        out["cloud_phot_press"] = jnp.stack(clp)
        out["other_phot_press"] = jnp.stack(olp)
        out["cfunc"] = jnp.stack(cfs)
    if diag:
        out.update(lines=lines, cia=cia, rayleigh=rayl, hmbff=hmbff,
                   cloud_ext=cext, cloud_scat=cscat, cloud_gg=cgg)
    return out
