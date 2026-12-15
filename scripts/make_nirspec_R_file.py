#!/usr/bin/env python3
"""Make a Brewster R-file for a JWST/NIRSpec spectrum from the Shajib et
al. (2025, arXiv:2507.03746) measured resolution, instead of the generic
prescription.

Shajib et al. Eq. 2 gives the instrumental dispersion (km/s)

    sigma_inst(lam) = sqrt( [sigma'_piv / (1 + alpha (lam - lam_piv)/1um)]**2
                            - sigma_PN**2 )

with sigma_PN = 6.90 km/s (the planetary nebula's own line width), and
R = c / (2.355 sigma_inst), i.e. R = lam / FWHM. Table 1 coefficients are
in SHAJIB2025 below. The FS values were measured with the S200A1 slit
(0.2"). The subarray (e.g. SUB2048) and readout only choose which detector
pixels are read, so they do not change the resolution. The FS G395H fit is
constrained by lines at roughly 3.0-4.4 um; outside that R is extrapolated.

The R-file has one row per observed data point, on the observed
wavelengths, because Brewster indexes logf_flag and scales against the
observed spectrum directly. Columns: R, wl (um), logf_flag, scales.

Tolerance regions: by default the spectrum is split at its largest
wavelength gap (the NRS1/NRS2 detector gap for G395H), giving
logf_flag 1 (NRS1, blue) and 2 (NRS2, red). Scale flags are all 0 (no
extra scaling parameters).

Usage:
    python scripts/make_nirspec_R_file.py MyObject_G395H_spectrum.dat \
        MyObject_G395H_R_file.txt [--mode FS --grating G395H --filter F290LP]
        [--split 3.73 | --n-regions 1]
"""
import argparse

import numpy as np

C_KMS = 299792.458
SIGMA_PN = 6.90  # km/s, Shajib et al. 2025 Sect. 3.2

# (mode, grating, filter): (lam_piv [um], sigma'_piv [km/s], alpha)
# Shajib et al. 2025, Table 1.
SHAJIB2025 = {
    ("FS", "G140M", "F070LP"): (1.011102, 126.08, 0.8313),
    ("FS", "G140H", "F070LP"): (1.011102, 51.41, 0.4487),
    ("FS", "G140M", "F100LP"): (1.334724, 96.94, 0.7540),
    ("FS", "G140H", "F100LP"): (1.334724, 41.62, 0.6857),
    ("FS", "G235M", "F170LP"): (2.276589, 97.92, 0.5543),
    ("FS", "G235H", "F170LP"): (2.276589, 39.19, 0.4635),
    ("FS", "G395M", "F290LP"): (3.847454, 103.62, 0.1872),
    ("FS", "G395H", "F290LP"): (3.847454, 39.80, 0.1667),
    ("IFS", "G140M", "F100LP"): (1.353959, 115.80, 0.7622),
    ("IFS", "G140H", "F100LP"): (1.353959, 46.50, 0.8331),
    ("IFS", "G235M", "F170LP"): (2.293852, 110.75, 0.5627),
    ("IFS", "G235H", "F170LP"): (2.293852, 41.70, 0.4988),
    ("IFS", "G395M", "F290LP"): (3.889171, 109.09, 0.2317),
    ("IFS", "G395H", "F290LP"): (3.889171, 41.17, 0.2178),
    ("MOS", "G140H", "F100LP"): (1.339832, 40.97, 0.6132),
    ("MOS", "G235H", "F170LP"): (2.285178, 41.15, 0.4775),
    ("MOS", "G395H", "F290LP"): (3.862143, 40.48, 0.1594),
}


def sigma_inst(wl_um, mode="FS", grating="G395H", filt="F290LP"):
    """Instrumental dispersion (km/s) at wl_um (Shajib et al. 2025 Eq. 2)."""
    key = (mode.upper(), grating.upper(), filt.upper())
    if key not in SHAJIB2025:
        raise ValueError(f"No Shajib et al. (2025) fit for {key}; "
                         f"available: {sorted(SHAJIB2025)}")
    lam_piv, sig_piv, alpha = SHAJIB2025[key]
    wl_um = np.asarray(wl_um, dtype=float)
    sig_p = sig_piv / (1.0 + alpha * (wl_um - lam_piv))
    return np.sqrt(sig_p**2 - SIGMA_PN**2)


def resolution(wl_um, mode="FS", grating="G395H", filt="F290LP"):
    """R = lambda / FWHM = c / (2.355 sigma_inst)."""
    return C_KMS / (2.355 * sigma_inst(wl_um, mode, grating, filt))


def tolerance_flags(wl_um, split=None, n_regions=2):
    """logf_flag per point: 1 below the split, 2 above it. With split=None
    the split is the middle of the largest wavelength gap."""
    wl_um = np.asarray(wl_um, dtype=float)
    if np.any(np.diff(wl_um) <= 0):
        raise ValueError("wavelengths must be strictly increasing")
    if n_regions == 1:
        return np.ones_like(wl_um)
    if n_regions != 2:
        raise ValueError("n_regions must be 1 or 2")
    if split is None:
        dw = np.diff(wl_um)
        i = int(np.argmax(dw))
        if dw[i] < 10.0 * np.median(dw):
            raise ValueError("no detector gap found; give split explicitly")
        split = 0.5 * (wl_um[i] + wl_um[i + 1])
    flags = np.where(wl_um < split, 1.0, 2.0)
    if flags.min() == flags.max():
        raise ValueError(f"split {split} leaves one region empty")
    return flags


def make_R_file(obs_file, out_file, mode="FS", grating="G395H",
                filt="F290LP", split=None, n_regions=2, fit_range=None):
    """Write the R-file for obs_file (first column wavelength in um).
    Returns the (N, 4) array written."""
    wl = np.loadtxt(obs_file, usecols=0)
    R = resolution(wl, mode, grating, filt)
    flags = tolerance_flags(wl, split, n_regions)
    out = np.column_stack((R, wl, flags, np.zeros_like(wl)))
    header = (f"R from Shajib et al. 2025 (arXiv:2507.03746) Eq. 2, "
              f"{mode} {grating}/{filt}\n"
              f"columns: R  wl(um)  logf_flag  scales")
    np.savetxt(out_file, out, fmt=["%.6f", "%.7f", "%d", "%d"],
               header=header)
    for f in np.unique(flags):
        m = flags == f
        print(f"logf_flag {int(f)}: {wl[m][0]:.4f}-{wl[m][-1]:.4f} um, "
              f"{m.sum()} points, R {R[m].min():.0f}-{R[m].max():.0f}")
    if fit_range is not None:
        n_out = np.sum((wl < fit_range[0]) | (wl > fit_range[1]))
        if n_out:
            print(f"note: {n_out} points lie outside "
                  f"{fit_range[0]}-{fit_range[1]} um, where R is "
                  f"extrapolated")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("obs_file")
    p.add_argument("out_file")
    p.add_argument("--mode", default="FS")
    p.add_argument("--grating", default="G395H")
    p.add_argument("--filter", dest="filt", default="F290LP")
    p.add_argument("--split", type=float, default=None,
                   help="wavelength (um) between tolerance regions 1 and 2")
    p.add_argument("--n-regions", type=int, default=2, choices=(1, 2))
    a = p.parse_args()
    fit_range = (3.0, 4.4) if (a.mode.upper(), a.grating.upper()) == \
        ("FS", "G395H") else None
    make_R_file(a.obs_file, a.out_file, a.mode, a.grating, a.filt,
                a.split, a.n_regions, fit_range)


if __name__ == "__main__":
    main()
