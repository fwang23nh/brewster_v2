"""Host-side (NumPy) preparation for the JAX backend.

Everything here is small: it depends on the number of layers, gases and
clouds, or on the Mie grid, but not on the (large) working wavenumber grid.
It reproduces the corresponding Fortran routines (main_mod, atmos_ops_mod,
gas_opacity_mod and clouds_mod) step by step, including where the Fortran
works in single precision (``real``), so that the JAX results track the
Fortran ones closely. Comments name the Fortran routine being mirrored.

The wavenumber-dependent work (line mixing, continua, rebinning the cloud
opacities, radiative transfer) is done on the device in ``jax_kernels``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

F = np.float32
f64 = np.float64

# phys_const_mod.f90. Note R_GAS is a single-precision literal in the Fortran.
PI = 3.14159274
R_GAS = f64(F(8.3144621))
AVOGADRO = 6.02e23
K_BOLTZ = R_GAS / AVOGADRO
KBOLT_CGS = 1.38064853e-16
AMU = 1.6605402e-27
XH2, XHE, XH = 2.01588, 4.002602, 1.008

E4_SINGLE = f64(F(1e-4))     # the Fortran literal 1.e-4 (single precision)


def _f32(x):
    return np.asarray(x, dtype=F)


@dataclass
class Layers:
    """Per-layer quantities (main_mod::forward + atmos_ops)."""
    press: np.ndarray       # (nl,) bar, float64 of the float32 grid
    temp: np.ndarray        # (nl,)
    level_temp: np.ndarray  # (nl+1,)
    dz: np.ndarray
    dp: np.ndarray
    p_top: np.ndarray       # top-of-layer pressure used for photospheres
    ndens: np.ndarray
    mu: np.ndarray
    fH2: np.ndarray
    fHe: np.ndarray
    fH: np.ndarray
    fe: np.ndarray
    fHmin: np.ndarray
    vmr: np.ndarray         # (ngas, nl)
    ch4index: int           # 0-based, or -1


def fortran_names(gasnames, ngas, width=10):
    """Gas names exactly as main_mod sees them.

    The Fortran copies each name into a character(len=10) field and compares
    trim(name) with "ch4". trim() only removes trailing blanks, so names
    padded with NUL bytes (as plain NumPy byte strings are) never match.
    Reproduce that: take the raw fixed-width bytes, truncate to 10
    characters, strip trailing blanks only. utils.fortran_gasnames gives
    blank-padded names, which match.

    Older runs (and pickled runargs) stored the names as a 2-D (ngas, 10)
    character array. f2py does not pass that as one name per row, and the
    Fortran never recognised CH4 from it (checked for C and Fortran order,
    blank or NUL padded), so no name matches in that case.
    """
    a = np.asarray(gasnames)
    if a.ndim == 2:                       # legacy (ngas, nchar) character array
        return [""] * ngas
    width_in = a.dtype.itemsize
    raw = np.ascontiguousarray(a).tobytes()
    rows = [raw[i * width_in:(i + 1) * width_in] for i in range(a.size)]
    out = []
    for r in rows[:ngas]:
        r = r[:width].ljust(width, b" ")
        out.append(r.decode("latin-1").rstrip(" "))
    return out


def layers(press32, temp, logg, logvmr, molmass, gasnames, bff, do_bff):
    """main_mod::forward up to the number densities, plus set_temp_levels."""
    P = f64(_f32(press32))
    T = np.asarray(temp, dtype=f64)
    nl = P.size
    vmr = np.power(10.0, np.asarray(logvmr, dtype=f64))
    molmass = f64(_f32(molmass))
    ngas = vmr.shape[0]

    ch4index = -1
    for i, n in enumerate(fortran_names(gasnames, ngas)):
        if n in ("ch4", "12C1H4"):
            ch4index = i

    bulk_from_table = do_bff == 1 and np.shape(bff)[0] >= 5
    if do_bff == 1:
        bff = np.asarray(bff, dtype=f64)
        fe, fH, fHmin = (np.power(10.0, bff[k]) for k in range(3))
    else:
        fe = fH = fHmin = np.zeros(nl)

    fH2 = np.empty(nl)
    fHe = np.empty(nl)
    mu = np.empty(nl)
    if bulk_from_table:
        # e-, H, H-, H2, He from the table, scaled together to fill what the
        # trace gases leave (main_mod; zero if the trace gases reach 1)
        fe, fH, fHmin = fe.copy(), fH.copy(), fHmin.copy()
        tH2, tHe = np.power(10.0, bff[3]), np.power(10.0, bff[4])
        for l in range(nl):
            trace = 0.0
            for g in range(ngas):
                trace += vmr[g, l]
            remain = 1.0 - trace
            bulk = fe[l] + fH[l] + fHmin[l] + tH2[l] + tHe[l]
            scale = remain / bulk if (remain > 0.0 and bulk > 0.0) else 0.0
            fe[l] *= scale
            fH[l] *= scale
            fHmin[l] *= scale
            fH2[l] = scale * tH2[l]
            fHe[l] = scale * tHe[l]
    fratio = F(0.84)
    for l in range(nl):
        s = 0.0
        for g in range(ngas):
            s += vmr[g, l]
        if not bulk_from_table:
            # H2/He split: allelse, fboth and fratio are single precision in Fortran
            allelse = F(s + fe[l] + fH[l] + fHmin[l])
            fboth = F(1.0) - allelse
            fH2[l] = f64(fratio * fboth)
            fHe[l] = f64((F(1.0) - fratio) * fboth)
        m = 0.0
        for g in range(ngas):
            m += vmr[g, l] * molmass[g]
        mu[l] = ((fH2[l] * XH2) + (fHe[l] * XHE) + (fH[l] * XH)
                 + (fHmin[l] * XH) + m)

    # layer_thickness; grav = 10**logg / 100 in single precision
    grav = f64(F(F(10.0) ** F(logg)) / F(100.0))
    dz = np.empty(nl)
    dp = np.empty(nl)
    p_top = np.empty(nl)
    for i in range(nl):
        R_spec = K_BOLTZ / (mu[i] * AMU)
        if i == nl - 1:
            p1 = math.exp(0.5 * math.log(P[i - 1] * P[i]))
            p2 = P[i] ** 2 / p1
        else:
            p1 = math.exp((1.5 * math.log(P[i])) - (0.5 * math.log(P[i + 1])))
            p2 = math.exp(0.5 * math.log(P[i] * P[i + 1]))
        dp[i] = p2 - p1
        dz[i] = abs((R_spec * T[i] / grav) * math.log(p1 / p2))
        p_top[i] = p1
    ndens = 1.0e5 * P / (K_BOLTZ * T)

    return Layers(press=P, temp=T, level_temp=level_temps(P, T), dz=dz, dp=dp,
                  p_top=p_top, ndens=ndens, mu=mu, fH2=fH2, fHe=fHe, fH=fH,
                  fe=fe, fHmin=fHmin, vmr=vmr, ch4index=ch4index)


def level_temps(P, T):
    """atmos_ops::set_temp_levels."""
    nl = P.size
    logP = np.log10(P)
    lev = np.empty(nl + 1)
    for i in range(nl):
        if i == 0:
            p1 = math.exp((1.5 * math.log(P[i])) - (0.5 * math.log(P[i + 1])))
            p2 = math.exp(0.5 * math.log(P[i] * P[i + 1]))
            grad = (T[i + 1] - T[i]) / (logP[i + 1] - logP[i])
            lev[i] = T[i] + grad * (math.log10(p1) - logP[i])
            lev[i + 1] = T[i] + grad * (math.log10(p2) - logP[i])
        elif i == nl - 1:
            p1 = math.exp(0.5 * math.log(P[i - 1] * P[i]))
            p2 = P[i] ** 2 / p1
            grad = (T[i] - T[i - 1]) / (logP[i] - logP[i - 1])
            lev[i + 1] = T[i] + grad * (math.log10(p2) - logP[i])
        else:
            p2 = math.exp(0.5 * math.log(P[i] * P[i + 1]))
            grad = (T[i + 1] - T[i]) / (logP[i + 1] - logP[i])
            lev[i + 1] = T[i] + grad * (math.log10(p2) - logP[i])
    return lev


def _nearest_single(grid32, t):
    """minloc(abs(grid - t)) with the difference stored in single precision."""
    tdiff = F(np.abs(f64(grid32) - t))
    return int(np.argmin(tdiff))


def line_brackets(linetemps32, lay: Layers):
    """gas_opacity::line_mixer temperature brackets.

    Returns (a, b, c, fac) per layer such that, for each gas,
    log10 sigma = (K[a] - K[b]) * fac + K[c], exactly as the Fortran forms it.
    """
    lt = _f32(linetemps32)
    n = lt.size
    loglt = np.log10(lt)                    # single-precision log10
    nl = lay.temp.size
    a = np.empty(nl, dtype=np.int32)
    b = np.empty(nl, dtype=np.int32)
    c = np.empty(nl, dtype=np.int32)
    fac = np.empty(nl)
    for l in range(nl):
        T = lay.temp[l]
        t1 = _nearest_single(lt, T)
        t2 = t1 + 1 if f64(lt[t1]) < T else t1 - 1
        if T <= lt[0]:
            t1, t2 = 0, 1
        elif T >= lt[n - 1]:
            t1, t2 = n - 2, n - 1
        logT = math.log10(T)
        if t1 > t2:                          # torder 1
            fac[l] = (logT - f64(loglt[t2])) / f64(F(loglt[t1] - loglt[t2]))
            a[l], b[l], c[l] = t1, t2, t2
        else:                                # torder 2
            fac[l] = (logT - f64(loglt[t1])) / f64(F(loglt[t2] - loglt[t1]))
            a[l], b[l], c[l] = t2, t1, t1
        if T > lt[n - 1]:                    # extrapolate above the grid
            fac[l] = (logT - f64(loglt[t2])) / f64(F(loglt[t2] - loglt[t1]))
            a[l], b[l], c[l] = t2, t1, t2
    # column factor per gas and layer: VMR * ndens * dz * 1d-4
    colfac = (lay.vmr * lay.ndens[None, :]) * lay.dz[None, :] * 1e-4
    return a, b, c, fac, colfac


def cia_brackets(ciatemps32, lay: Layers):
    """gas_opacity::get_cia temperature brackets and layer amplitudes."""
    ct = _f32(ciatemps32)
    n = ct.size
    logct = np.log10(ct)
    nl = lay.temp.size
    t1s = np.empty(nl, dtype=np.int32)
    t2s = np.empty(nl, dtype=np.int32)
    fac = np.empty(nl, dtype=F)
    amp = np.empty(nl)
    for l in range(nl):
        T = lay.temp[l]
        t1 = _nearest_single(ct, T)
        if f64(ct[t1]) < T:
            t2 = t1 + 1
        else:
            t2 = t1
            t1 = t2 - 1
        if T < ct[0]:
            t1, t2 = 0, 1
        elif T > ct[n - 1]:
            t1, t2 = n - 2, n - 1
        if t1 == -1:                         # Fortran tcia1 == 0
            t1, t2 = 0, 1
        fac[l] = F((math.log10(T) - f64(logct[t1])) / f64(F(logct[t2] - logct[t1])))
        n_amg = F((lay.press[l] / f64(F(1.01325))) * (f64(F(273.15)) / T))
        amp[l] = f64(n_amg * n_amg) * lay.fH2[l] * lay.dz[l] * 100.0
        t1s[l], t2s[l] = t1, t2
    return t1s, t2s, fac, amp


# ---------------------------------------------------------------------------
# Clouds on the Mie grid (clouds_mod::cloudcalcs up to the rebinning)
# ---------------------------------------------------------------------------

def mie_radius_grid(nrad):
    rmin = f64(F(1e-7))
    vrat = f64(F(2.2))
    pw = f64(F(1.0) / F(3.0))
    f1 = (2 * vrat / (1 + vrat)) ** pw
    f2 = (2 / (1 + vrat)) ** pw * vrat ** (pw - 1)
    expo = f64(F(np.arange(nrad, dtype=F)) / F(3.0))
    radius = rmin * vrat ** expo
    return radius, f1 * radius, f2 * radius


def _is_powerlaw(name):
    n = name.decode() if isinstance(name, bytes) else str(name)
    n = n.strip()
    return ("grey" in n) or ("power" in n)


def cloud_opacity_on_mie_grid(cloudprof, cloudrad, cloudsig, cloudmap,
                              cloud_opaname, sizdist, clouddata, miewave, mierad):
    """Cloud extinction, scattering and g*scattering on the Mie grid.

    Returns ext, scat, cqs with shape (npatch, nlayers, nmiewave) and the
    per-patch 'cloudy' flag.
    """
    cloudmap = np.asarray(cloudmap)
    npatch, ncloud = cloudmap.shape
    prof = np.asarray(cloudprof, dtype=f64)
    nl = prof.shape[0]
    miewave = np.asarray(miewave, dtype=f64)
    nmie = miewave.size
    cloudy = np.array([np.any(cloudmap[p] != 0) for p in range(npatch)])
    ext = np.zeros((npatch, nl, nmie))
    scat = np.zeros((npatch, nl, nmie))
    cqs = np.zeros((npatch, nl, nmie))
    if not cloudy.any():
        return ext, scat, cqs, cloudy

    mierad = np.asarray(mierad, dtype=f64)
    nrad = mierad.size
    radius, _, dr = mie_radius_grid(nrad)
    if np.any(np.abs(radius - mierad) > 0.001 * radius):
        raise ValueError("Radius grid mismatch in mie data")
    loc1 = int(np.argmin(np.abs(miewave - E4_SINGLE)))
    rad = np.asarray(cloudrad, dtype=f64)
    sig = np.asarray(cloudsig, dtype=f64)
    data = np.asarray(clouddata, dtype=f64)
    sizdist = np.atleast_1d(sizdist)
    lam_um = miewave * 1e4
    sq2pi = math.sqrt(2.0 * PI)

    # Vectorised over layers. For each patch the clouds are added in order,
    # layer by layer, as in the Fortran. The normalisations are summed over
    # radius sequentially, as the Fortran does; the opacity sums over radius
    # are matrix products (agree with the Fortran to ~1e-15).
    for p in range(npatch):
        if not cloudy[p]:
            continue
        for c in range(ncloud):
            if cloudmap[p, c] == 0:
                continue                     # dtau1 stays 0 for this patch
            L = np.nonzero(prof[:, c] > 1e-6)[0]
            if L.size == 0:
                continue
            dtau = prof[L, c]
            if _is_powerlaw(cloud_opaname[c]):
                e = dtau[:, None] * lam_um[None, :] ** sig[L, c][:, None]
                ext[p, L] += e
                scat[p, L] += e * rad[L, c][:, None]
            elif sizdist[c] == 2:            # log-normal
                rsig = 1.0 + (sig[L, c] * 4)
                rg = rad[L, c] * E4_SINGLE
                lr = np.log(rsig)[:, None]
                a1 = dr[None, :] / (sq2pi * radius[None, :] * lr)
                a2 = -(np.log(radius[None, :] / rg[:, None])) ** 2 / (2 * lr ** 2)
                # exp(a2) scaled by exp(-tmax) here and below (cancels
                # exactly; no underflow when rg is far from the radius grid)
                tmax = np.max(a2, axis=1)
                q = PI * radius ** 2 * data[c, 1, loc1, :]
                norm = np.zeros(L.size)
                for i in range(nrad):
                    norm = norm + (q[i] * a1[:, i] * np.exp(a2[:, i] - tmax))
                ndz = dtau / norm
                rr = mierad[None, :]
                a1 = dr[None, :] / (sq2pi * rr * lr)
                a2 = -(np.log(rr / rg[:, None])) ** 2 / (2 * lr ** 2)
                pir2ndz = ndz[:, None] * PI * rr ** 2 * a1 * np.exp(a2 - tmax[:, None])   # (nL, nrad)
                # sums over radius as matrix products: (nL, nrad) @ (nrad, nmie)
                ext[p, L] += pir2ndz @ data[c, 1].T
                scat[p, L] += pir2ndz @ data[c, 0].T
                cqs[p, L] += pir2ndz @ data[c, 2].T
            elif sizdist[c] == 1:            # Hansen
                a = rad[L, c] * 1e-4
                b = sig[L, c]
                rr = radius[None, :]
                arg1 = (-rr / (a * b)[:, None]) + np.log(dr)[None, :]
                arg2 = ((1.0 - 3.0 * b) / b)[:, None] * np.log(rr)
                argext = np.log(data[c, 1, loc1, :] * PI * radius ** 2.0)[None, :]
                # log-sum-exp (shifted by the largest term), as clouds_mod:
                # no underflow/overflow for extreme a, b
                t = arg1 + arg2 + argext
                tmax = np.max(t, axis=1)
                terms = np.exp(t - tmax[:, None])
                bot = np.zeros(L.size)
                for i in range(nrad):
                    bot = bot + terms[:, i]
                logcon = np.log(dtau) - (tmax + np.log(bot))
                base = np.exp(logcon[:, None] + arg1 + arg2)             # (nL, nrad)
                pir2 = PI * radius ** 2
                # The Fortran sums exp(logcon + arg1 + arg2 + log(Q pi r^2));
                # factoring the exponential turns the sums over radius into
                # matrix products (differences at the 1e-16 level).
                ext[p, L] += base @ (data[c, 1] * pir2).T
                scat[p, L] += base @ (data[c, 0] * pir2).T
                cqs[p, L] += base @ (data[c, 2] * pir2).T
    return ext, scat, cqs, cloudy


def mie_rebin_indices(miewave, wavenum, block=8192):
    """clouds_mod rebinning indices/weights (Mie grid -> working grid).

    Vectorised version of the Fortran loop (minloc = first minimum, as
    np.argmin); identical results.
    """
    miewaven = 1.0 / np.asarray(miewave, dtype=f64)
    wavenum = np.asarray(wavenum, dtype=f64)
    n = wavenum.size
    o1 = np.empty(n, dtype=np.int64)
    for s in range(0, n, block):
        w = wavenum[s:s + block]
        o1[s:s + block] = np.argmin(np.abs(miewaven[None, :] - w[:, None]), axis=1)
    below = miewaven[o1] < wavenum
    w1 = np.where(below, o1, o1 - 1)
    w2 = np.where(below, o1 + 1, o1)
    fac = (wavenum - miewaven[w1]) / (miewaven[w2] - miewaven[w1])
    return w1.astype(np.int32), w2.astype(np.int32), fac
