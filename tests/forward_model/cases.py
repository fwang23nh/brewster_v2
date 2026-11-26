"""Synthetic, self-contained forward-model test cases.

These cases exercise every branch of the Fortran forward model (``marv``)
without needing the shared Linelists/ or Clouds/ folders. The line list and
Mie tables are synthetic but physically shaped; the CIA table is the real
``data/CIA_DS_aug_2015.dat`` shipped with the repository.

They exist so that alternative backends (e.g. the JAX/GPU backend) can be
validated against the Fortran code stage by stage, using ``marv_diag``.

Usage
-----
>>> from tests.forward_model import cases
>>> inp = cases.build_case("mie_lognormal")
>>> ref = cases.run_fortran(inp, diag=True)
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CIA_FILE = REPO / "data" / "CIA_DS_aug_2015.dat"
NCIAWAVE = 1000
NCIATEMPS = 198

# Index labels for marv_diag outputs
DIAG_OPD_NAMES = ("lines", "cia", "rayleigh", "hmbff",
                  "cloud_ext", "cloud_scat", "cloud_gg")
STAGE_NAMES = ("setup", "lines", "continuum", "clouds", "rt")
DIAG_LAYER_NAMES = ("temp", "press", "dz", "dp", "ndens", "mu",
                    "fH2", "fHe", "fH", "fHmin")

CASE_NAMES = (
    "clear",            # gas only, two-stream
    "clear_bff",        # + H- bound-free / free-free, H2- ff
    "clear_hot_cold",   # T profile running off both ends of the line T grid
    "mie_lognormal",    # one log-normal Mie cloud
    "mie_hansen_grey",  # Hansen Mie cloud + power-law ("grey") cloud
    "patchy",           # two patches, cloud in patch 1 only
    "mie_ascending",    # Mie table with wavelength ascending (other ordering)
)


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

def wavenumber_grid(w1=0.8, w2=15.0, R=1000.0):
    """Constant-R grid, returned as ascending wavenumber (cm^-1), float64."""
    n = int(np.floor(R * np.log(w2 / w1)))
    lam = w1 * np.exp(np.arange(n) / R)          # um, ascending
    return np.asfortranarray(np.sort(1e4 / lam), dtype="float64")


def pressure_grid(nlayers=64):
    return np.asfortranarray(np.logspace(-4.0, 2.4, nlayers), dtype="float32")


def line_temps():
    return np.asfortranarray(np.geomspace(75.0, 3000.0, 27), dtype="float32")


def tp_profile(press, t_top=450.0, t_deep=2600.0, slope=0.33):
    p = np.asarray(press, dtype="float64")
    t = t_top + (t_deep - t_top) * (p / p.max()) ** slope
    return np.asfortranarray(t, dtype="float64")


GASES = (  # name, molmass (amu), logVMR. The first 5 are the default set.
    ("h2o", 18.02, -3.3),
    ("ch4", 16.04, -3.5),
    ("co", 28.01, -4.0),
    ("nh3", 17.03, -5.0),
    ("k", 39.10, -7.0),
    ("co2", 44.01, -6.0),
    ("na", 22.99, -6.5),
    ("h2s", 34.08, -5.5),
    ("feh", 56.85, -8.0),
    ("crh", 53.00, -8.5),
    ("tio", 63.87, -8.0),
    ("vo", 66.94, -8.5),
    ("ph3", 34.00, -7.0),
    ("hcn", 27.03, -7.0),
    ("c2h2", 26.04, -7.5),
)
DEFAULT_NGAS = 5


def synthetic_linelist(wavenum, press, temps, ngas, seed=1):
    """log10 cross-sections (cm^2/molecule), shape (ngas, npress, ntemps, nwave).

    Smooth band structure plus pseudo-random 'lines', with P and T
    dependence, so interpolation errors would show up.
    """
    rng = np.random.default_rng(seed)
    nu = np.asarray(wavenum, dtype="float64")
    logp = np.log10(press.astype("float64"))
    logt = np.log10(temps.astype("float64"))
    out = np.empty((ngas, press.size, temps.size, nu.size), dtype="float32", order="F")
    tshape = np.sin(nu / 500.0)
    for g in range(ngas):   # one gas at a time to bound memory at high R
        base = (-23.0 - 0.6 * g + 2.0 * np.sin(nu / (150.0 + 40.0 * g))
                + np.cos(nu / (900.0 + 75.0 * g))
                + rng.normal(0.0, 0.8, size=nu.size))
        for it, lt in enumerate(logt):
            row = (base + 1.2 * (lt - 3.0) * tshape).astype("float32")
            out[g, :, it, :] = row[None, :] + (0.35 * logp).astype("float32")[:, None]
    return out


def read_cia(wavenum):
    from forward_model.build import ciamod
    ciatemps = np.asfortranarray(np.zeros(NCIATEMPS), dtype="float32")
    cia = np.asfortranarray(np.zeros([4, NCIATEMPS, wavenum.size]), dtype="float32")
    ciamod.read_cia(str(CIA_FILE), NCIAWAVE, wavenum.copy(order="F"), cia, ciatemps)
    return cia, ciatemps


def mie_radius_grid(nrad=40):
    """Radius grid (cm) exactly as cloudcalcs expects (vrat=2.2, rmin=1e-7)."""
    return np.asfortranarray(1e-7 * 2.2 ** (np.arange(nrad) / 3.0), dtype="float64")


def synthetic_mie(nclouds, nmiewave=196, nrad=40, ascending=False, seed=2):
    """Synthetic Mie efficiencies via anomalous-diffraction-like shapes.

    Returns clouddata (ncloud, 3, nmiewave, nrad) with [qscat, qext, g*qscat],
    miewave (cm) and mierad (cm).
    """
    rng = np.random.default_rng(seed)
    lam_um = np.geomspace(0.3, 30.0, nmiewave)
    if not ascending:
        lam_um = lam_um[::-1]
    miewave = np.asfortranarray(lam_um * 1e-4, dtype="float64")
    mierad = mie_radius_grid(nrad)
    x = 2 * np.pi * mierad[None, :] / miewave[:, None]          # (wave, rad)
    data = np.zeros((nclouds, 3, nmiewave, nrad))
    for ic in range(nclouds):
        m = 1.4 + 0.2 * ic
        rho = 2 * x * (m - 1)
        qext = 2 - 4 / rho * np.sin(rho) + 4 / rho**2 * (1 - np.cos(rho))
        qext = np.maximum(qext, 1e-8) + 1e-3 * rng.random(qext.shape)
        w0 = 0.6 + 0.35 * x / (1 + x)
        g = 0.85 * x**2 / (1 + x**2)
        qscat = qext * w0
        data[ic, 0] = qscat
        data[ic, 1] = qext
        data[ic, 2] = g * qscat
    return np.asfortranarray(data, dtype="float64"), miewave, mierad


def cloud_slab(press, p_top, p_bot, tau_total, value):
    """Per-layer dtau(1um) for a slab, plus constant per-layer radius/sig."""
    p = np.asarray(press, dtype="float64")
    inside = (p >= p_top) & (p <= p_bot)
    prof = np.where(inside, tau_total / max(inside.sum(), 1), 0.0)
    return prof, np.full(p.size, value[0]), np.full(p.size, value[1])


# ---------------------------------------------------------------------------
# Case builder
# ---------------------------------------------------------------------------

def build_case(name, R=1000.0, w1=0.8, w2=15.0, nlayers=64, ngas=DEFAULT_NGAS):
    """Return a dict of all marv inputs for the named case."""
    if name not in CASE_NAMES:
        raise ValueError(f"unknown case {name!r}; choose from {CASE_NAMES}")

    wavenum = wavenumber_grid(w1, w2, R)
    press = pressure_grid(nlayers)
    linetemps = line_temps()
    if name == "clear_hot_cold":
        temp = tp_profile(press, t_top=60.0, t_deep=3600.0)
    else:
        temp = tp_profile(press)

    if not 1 <= ngas <= len(GASES):
        raise ValueError(f"ngas must be 1..{len(GASES)}")
    gases = GASES[:ngas]
    gasnames = np.array([g[0] for g in gases], dtype="S15")
    molmass = np.asfortranarray([g[1] for g in gases], dtype="float32")
    logVMR = np.asfortranarray(
        np.repeat(np.array([g[2] for g in gases])[:, None], nlayers, axis=1)
        + 0.1 * np.sin(np.arange(nlayers) / 7.0)[None, :], dtype="float64")
    linelist = synthetic_linelist(wavenum, press, linetemps, ngas)
    cia, ciatemps = read_cia(wavenum)

    do_bff = 1 if name == "clear_bff" else 0
    lp = np.log10(press.astype("float64"))
    bff = np.asfortranarray(np.vstack([
        -8.0 + 0.5 * lp,      # log fe
        -5.0 + 0.3 * lp,      # log fH
        -10.0 + 0.4 * lp,     # log fH-
    ]), dtype="float64")

    # --- clouds ---
    if name.startswith("clear"):
        npatch, nclouds = 1, 1
        cloudmap = np.zeros((1, 1), dtype="int32")
        cloudsize = np.zeros(1, dtype="int32")
        names = ["clear"]
        clouddata = np.zeros((1, 3, 1, 1))
        miewave = np.zeros(1)
        mierad = np.zeros(1)
        cloudprof = np.zeros((nlayers, 1))
        cloudrad = np.zeros((nlayers, 1))
        cloudsig = np.zeros((nlayers, 1))
        pcover = np.array([1.0])
    else:
        if name == "mie_hansen_grey":
            nclouds = 2
            cloudsize = np.array([1, 0], dtype="int32")
            names = ["MgSiO3", "powerlaw"]
        else:
            nclouds = 1
            cloudsize = np.array([2], dtype="int32")
            names = ["Fe"]
        clouddata, miewave, mierad = synthetic_mie(
            nclouds, ascending=(name == "mie_ascending"))
        cloudprof = np.zeros((nlayers, nclouds))
        cloudrad = np.zeros((nlayers, nclouds))
        cloudsig = np.zeros((nlayers, nclouds))
        if cloudsize[0] == 2:      # log-normal: rg (um), rsig in [0,1]
            prof, rad, sig = cloud_slab(press, 1.0, 12.0, 3.0, (0.8, 0.4))
        else:                      # Hansen: a (um), b
            prof, rad, sig = cloud_slab(press, 0.5, 8.0, 2.0, (1.5, 0.15))
        cloudprof[:, 0], cloudrad[:, 0], cloudsig[:, 0] = prof, rad, sig
        if nclouds == 2:           # power law: rg = albedo, rsig = index
            prof, rad, sig = cloud_slab(press, 0.02, 0.2, 0.5, (0.7, -1.5))
            cloudprof[:, 1], cloudrad[:, 1], cloudsig[:, 1] = prof, rad, sig
        if name == "patchy":
            npatch = 2
            cloudmap = np.array([[1], [0]], dtype="int32")
            pcover = np.array([0.6, 0.4])
        else:
            npatch = 1
            cloudmap = np.ones((1, nclouds), dtype="int32")
            pcover = np.array([1.0])

    return dict(
        name=name,
        temp=temp, logg=4.9, R2D2=1.5e-19,
        gasnames=gasnames, molmass=molmass, logVMR=logVMR,
        pcover=np.asfortranarray(pcover, dtype="float32"),
        cloudmap=np.asfortranarray(cloudmap, dtype="int32"),
        cloud_opaname=np.array(names, dtype="S50"),
        cloudsize=np.asfortranarray(cloudsize, dtype="int32"),
        clouddata=np.asfortranarray(clouddata, dtype="float64"),
        miewave=np.asfortranarray(miewave, dtype="float64"),
        mierad=np.asfortranarray(mierad, dtype="float64"),
        cloudrad=np.asfortranarray(cloudrad, dtype="float64"),
        cloudsig=np.asfortranarray(cloudsig, dtype="float64"),
        cloudprof=np.asfortranarray(cloudprof, dtype="float64"),
        linetemps=linetemps, press=press, wavenum=wavenum,
        linelist=linelist, cia=cia, ciatemps=ciatemps,
        use_disort=0, do_bff=do_bff, bff=bff,
    )


# ---------------------------------------------------------------------------
# Run the Fortran model
# ---------------------------------------------------------------------------

def run_fortran(inp, gnostics=1, diag=False, opacities=True, copy_inputs=True):
    """Run marv (or marv_diag) on a case dict.

    Returns a dict with spectrum outputs and, if diag, intermediate arrays
    and per-stage wall-clock timings (``timing``, seconds: setup, lines,
    continuum, clouds, RT). With ``opacities=False`` the large per-stage
    opacity arrays are skipped (timings and layer properties only).
    Inputs are copied first unless ``copy_inputs=False`` (saves memory for
    large line lists; marv does not modify the arrays in practice).
    The spectrum is returned in Fortran order (ascending wavenumber), i.e.
    before the reversal that test_module.modelspec applies.
    """
    from forward_model.build import forwardmodel

    if copy_inputs:
        c = {k: (np.copy(v, order="F") if isinstance(v, np.ndarray) else v)
             for k, v in inp.items()}
    else:
        c = dict(inp)
    npatch = c["cloudmap"].shape[0]
    nwave = c["wavenum"].size
    nlayers = c["press"].size
    out_spec = np.zeros((2, nwave), order="F")
    if gnostics:
        clp = np.zeros((npatch, nwave), order="F")
        olp = np.zeros((npatch, nwave), order="F")
        cf = np.zeros((npatch, nwave, nlayers), order="F")
    else:
        clp = np.zeros((1, 1), order="F")
        olp = np.zeros((1, 1), order="F")
        cf = np.zeros((1, 1, 1), order="F")

    args = (c["temp"], c["logg"], c["R2D2"], c["gasnames"], c["molmass"],
            c["logVMR"], c["pcover"], c["cloudmap"], c["cloud_opaname"],
            c["cloudsize"], c["clouddata"], c["miewave"], c["mierad"],
            c["cloudrad"], c["cloudsig"], c["cloudprof"], c["linetemps"],
            c["press"], c["wavenum"], c["linelist"], c["cia"], c["ciatemps"],
            c["use_disort"], gnostics, c["do_bff"], c["bff"],
            out_spec, clp, olp, cf)

    out = {}
    if diag:
        shape = (7, npatch, nlayers, nwave) if opacities else (1, 1, 1, 1)
        d_opd = np.zeros(shape, order="F")
        d_lay = np.zeros((nlayers, 10), order="F")
        d_tlev = np.zeros(nlayers + 1, order="F")
        d_time = np.zeros(5, order="F")
        forwardmodel.marv_diag(*args, d_opd, d_lay, d_tlev, d_time)
        out["timing"] = d_time
        if opacities:
            out.update({f"opd_{n}": d_opd[i] for i, n in enumerate(DIAG_OPD_NAMES)})
        out.update({f"layer_{n}": d_lay[:, i] for i, n in enumerate(DIAG_LAYER_NAMES)})
        out["level_temp"] = d_tlev
    else:
        forwardmodel.marv(*args)

    out["wavelength"] = out_spec[0].copy()
    out["flux"] = out_spec[1].copy()
    if gnostics:
        out["cloud_phot_press"] = clp
        out["other_phot_press"] = olp
        out["cfunc"] = cf
    return out


# ---------------------------------------------------------------------------
# Backend-interface view of a case
# ---------------------------------------------------------------------------

def to_backend_inputs(inp):
    """Split a case dict into (OpacityData, AtmosphereState) for the backends."""
    from forward_model.backends import AtmosphereState, OpacityData
    data = OpacityData(
        wavenum=inp["wavenum"], press=inp["press"], linetemps=inp["linetemps"],
        linelist=inp["linelist"], gasnames=inp["gasnames"],
        molmass=inp["molmass"], cia=inp["cia"], ciatemps=inp["ciatemps"],
        clouddata=inp["clouddata"], miewave=inp["miewave"], mierad=inp["mierad"])
    state = AtmosphereState(
        temp=inp["temp"], logg=inp["logg"], R2D2=inp["R2D2"],
        logVMR=inp["logVMR"], pcover=inp["pcover"], cloudmap=inp["cloudmap"],
        cloud_opaname=inp["cloud_opaname"], cloudsize=inp["cloudsize"],
        cloudprof=inp["cloudprof"], cloudrad=inp["cloudrad"],
        cloudsig=inp["cloudsig"], bff=inp["bff"], do_bff=inp["do_bff"],
        use_disort=inp["use_disort"])
    return data, state
