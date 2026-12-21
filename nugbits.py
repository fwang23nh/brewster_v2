#!/usr/bin/env python
"""Bits for McNuggets, the Brewster post-processing tool (see mcnuggets.py).

- read_driver: run name and output directory from a retrieval driver file
- load_run: the pickled run arguments and configuration of a retrieval
- get_samples: posterior draws from the end of an emcee chain
- planck_tail, bolometric_flux: Planck estimate of the flux beyond the end of the spectrum
- teffRM: log10(Lbol/Lsun), Teff, R and M for one parameter vector
"""
import ast
import os
from collections import namedtuple
from copy import copy

import numpy as np
from scipy.integrate import trapezoid

import settings
import test_module
import utils

__author__ = "Ben Burningham, Fei Wang"
__license__ = "GPL"
__status__ = "Development"

DERIVED = ("log_Lbol", "Teff", "R", "M")   # columns appended to each sample

PARSEC = 3.086e16          # m
L_SUN = 3.828e26           # W
SIGMA_SB = 5.670367e-8     # W m-2 K-4
R_JUP = 71492e3            # m (output radius unit)
M_JUP = 1.898e27           # kg
G_NEWTON = 6.67e-11


# ---------------------------------------------------------------- driver files

class _ConstantFolder(ast.NodeVisitor):
    """Evaluate the simple module-level constants of a driver file without
    running it: literals, names already seen, +, f-strings, str(), os.path.join."""

    def __init__(self):
        self.names = {}
        self.attrs = {}     # e.g. io.runname = ...  ->  {'runname': value}
        self.kwargs = {}    # e.g. IOConfig(runname=..., outdir=...)

    def value(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.names:
            return self.names[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.value(node.left) + self.value(node.right)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                parts.append(str(self.value(v.value)) if isinstance(v, ast.FormattedValue)
                             else self.value(v))
            return "".join(parts)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.value(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self.value(node.operand)
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id == "str" and len(node.args) == 1:
                return str(self.value(node.args[0]))
            if (isinstance(f, ast.Attribute) and f.attr == "join"
                    and ast.unparse(f.value) in ("os.path", "path")):
                return os.path.join(*[self.value(a) for a in node.args])
        raise ValueError(ast.unparse(node))

    def visit_Module(self, node):
        for stmt in node.body:            # top level only, in order
            targets, value = [], None
            if isinstance(stmt, ast.Assign):
                targets, value = stmt.targets, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets, value = [stmt.target], stmt.value
            elif isinstance(stmt, ast.Expr):
                value = stmt.value
            if value is None:
                continue
            if isinstance(value, ast.Call):
                for kw in value.keywords:
                    if kw.arg in ("runname", "outdir"):
                        try:
                            self.kwargs[kw.arg] = self.value(kw.value)
                        except (ValueError, TypeError, KeyError):
                            pass
            for t in targets:
                try:
                    v = self.value(value)
                except (ValueError, TypeError, KeyError):
                    continue
                if isinstance(t, ast.Name):
                    self.names[t.id] = v
                elif isinstance(t, ast.Attribute):
                    self.attrs[t.attr] = v


def read_driver(path):
    """{'runname': ..., 'outdir': ...} from a retrieval driver file, read
    without running it. Understands `io.runname = ...` / `io.outdir = ...`
    (any object name), IOConfig(runname=..., outdir=...) and module-level
    RUNNAME / OUTDIR constants, with values built from string constants."""
    with open(path) as f:
        tree = ast.parse(f.read(), filename=str(path))
    c = _ConstantFolder()
    c.visit(tree)
    out = {}
    for key, const in (("runname", "RUNNAME"), ("outdir", "OUTDIR")):
        for source in (c.attrs, c.kwargs, {key: c.names.get(const)}):
            if source.get(key) is not None:
                out[key] = source[key]
                break
    missing = [k for k in ("runname", "outdir") if k not in out]
    if missing:
        raise ValueError(f"{path}: could not find {' and '.join(missing)} "
                         "(give --runname / --outdir)")
    return out


# ---------------------------------------------------------------- run files

def run_prefix(outdir, runname):
    return os.path.join(outdir, runname)


def load_run(prefix):
    """(args_instance, re_params, configs) from <prefix>_runargs.pic and _configs.pic."""
    args_instance = utils.pickle_load(prefix + "_runargs.pic")
    configs = utils.pickle_load(prefix + "_configs.pic")
    return args_instance, configs["re_params"], configs


def _chain_and_probs(prefix, fin):
    """(chain[walker, iteration, parameter], lnprob[walker, iteration], niter, source).
    fin: 1 the finished sampler (<prefix>.pk1), 0 the latest snapshot
    (<prefix>_snapshot.pic), 'auto' the sampler if it exists."""
    if fin == "auto":
        fin = 1 if os.path.exists(prefix + ".pk1") else 0
    fin = int(fin)
    if fin == 1:
        source = prefix + ".pk1"
        sampler = utils.pickle_load(source)
        chain = np.asarray(sampler.chain)
        probs = np.asarray(sampler.lnprobability)
    elif fin == 0:
        source = prefix + "_snapshot.pic"
        chain, probs = utils.pickle_load(source)
        chain, probs = np.asarray(chain), np.asarray(probs)
    else:
        raise ValueError("fin must be 0 (snapshot), 1 (finished sampler) or 'auto'")
    if chain.ndim != 3 or chain.shape[0] == 0 or chain.shape[2] == 0:
        raise ValueError(f"{source}: expected chain[walker, iteration, parameter]")
    if probs.shape != chain.shape[:2]:
        if probs.T.shape == chain.shape[:2]:      # emcee's iteration-major lnprobability
            probs = probs.T
        else:
            raise ValueError(f"{source}: lnprob shape {probs.shape} vs chain {chain.shape}")
    # snapshots are padded with all-zero iterations after the last one run
    populated = np.flatnonzero(np.any(chain != 0.0, axis=(0, 2)))
    if populated.size == 0:
        raise ValueError(f"{source}: no iterations")
    niter = populated[-1] + 1
    return chain, probs, niter, source


def get_samples(prefix, fin="auto", nsamples=100000, last=2000, seed=0):
    """nsamples posterior draws from the last `last` iterations of the chain
    (without replacement when there are enough, as V1's get_samples did with
    replacement). Returns (samples[nsamples, ndim], lnprob[nsamples], info)."""
    chain, probs, niter, source = _chain_and_probs(prefix, fin)
    start = max(0, niter - last)
    ndim = chain.shape[2]
    flat = chain[:, start:niter, :].reshape(-1, ndim)
    flatp = probs[:, start:niter].reshape(-1)
    ok = np.all(np.isfinite(flat), axis=1) & np.isfinite(flatp)
    flat, flatp = flat[ok], flatp[ok]
    if flat.shape[0] == 0:
        raise ValueError(f"{source}: no finite samples in iterations {start}-{niter}")
    rng = np.random.default_rng(seed)
    replace = nsamples > flat.shape[0]
    idx = rng.choice(flat.shape[0], size=nsamples, replace=replace)
    info = dict(source=source, niter=niter, start=start, pool=flat.shape[0],
                replace=replace, nwalkers=chain.shape[0])
    return flat[idx], flatp[idx], info


# ---------------------------------------------------------------- the physics

HC_K = 14387.7688      # h c / k, micron K


def _planck_shape(wave, T):
    """lam^-5 / (exp(hc / lam k T) - 1), lam in micron (B_lam up to a constant)."""
    with np.errstate(over="ignore"):
        return wave ** -5.0 / np.expm1(HC_K / (wave * T))


def _planck_beyond(lam, T):
    """int_lam^inf _planck_shape(l, T) dl = (T / hc_k)^4 int_0^x x^3 / (e^x - 1) dx,
    x = hc / (lam k T); the x-integral from its series (or small-x expansion)."""
    x = HC_K / (lam * T)
    if x < 0.1:
        # x^3/3 - x^4/8 + x^5/60 - x^7/5040 + x^9/272160
        g = x**3 / 3 - x**4 / 8 + x**5 / 60 - x**7 / 5040 + x**9 / 272160
    else:
        n = np.arange(1, int(np.ceil(40.0 / x)) + 3)
        g = np.pi**4 / 15 - np.sum(np.exp(-n * x) * (x**3 / n + 3 * x**2 / n**2
                                                       + 6 * x / n**3 + 6 / n**4))
    return (T / HC_K) ** 4 * g


def planck_tail(wave, flux, T, window=0.5):
    """Flux beyond the red end of the spectrum: a Planck function of
    temperature T, scaled so that it has the same mean flux as the spectrum
    over its last `window` micron:
        tail = S int_{lam_end}^inf B_lam(T) dlam,
        S = int F dlam / int B_lam(T) dlam over [lam_end - window, lam_end].
    wave in micron (ascending), flux per micron; returns flux in flux units."""
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    lam_end = wave[-1]
    sel = wave >= lam_end - window
    if np.count_nonzero(sel) < 2:
        sel = np.zeros(wave.size, bool)
        sel[-2:] = True
    w, f = wave[sel], flux[sel]
    S = trapezoid(f, w) / trapezoid(_planck_shape(w, T), w)
    return S * _planck_beyond(lam_end, T)


def bolometric_flux(wave, flux, r2d2, window=0.5, tol=1e-8, maxiter=100):
    """(Fbol, tail, Teff): the integrated spectrum plus a Planck tail beyond its
    red end (planck_tail) at the temperature it implies, found by iterating
    T -> ((int F + tail(T)) / (R2/D2 sigma))^(1/4) from the spectrum alone.
    window=None: no tail. For a blackbody spectrum this returns its own T."""
    f0 = trapezoid(flux, wave)
    teff = (f0 / r2d2 / SIGMA_SB) ** 0.25
    if not window or not np.isfinite(teff) or teff <= 0:
        return f0, 0.0, teff
    tail = 0.0
    for _ in range(maxiter):
        tail = planck_tail(wave, flux, teff, window)
        t_new = ((f0 + tail) / r2d2 / SIGMA_SB) ** 0.25
        if abs(t_new - teff) <= tol * teff:
            teff = t_new
            break
        teff = t_new
    return f0 + tail, tail, teff


def teffRM(theta, re_params, args_instance, sigDist, sigPhot, rng, tail_window=0.5):
    """[log10(Lbol/Lsun), Teff (K), R (R_Jup = 71492 km), M (M_Jup)] for one
    parameter vector, from the model spectrum over the loaded wavelength range.

    Teff comes from the spectrum and R2/D2 alone. For emcee runs R, M and
    Lbol also use one draw of the distance (N(dist, sigDist) pc) and of the
    flux calibration (N(0, sigPhot) mag, scaling R2/D2), shared by the three.
    MultiNest runs sample M and R directly, so no extra draws are made.
    The flux beyond the red end of the spectrum is added as a Planck tail at
    the resulting Teff, matched to the last `tail_window` micron
    (bolometric_flux); tail_window=None leaves it out (as V1). NaN fluxes are set to 0 (as in V1); a spectrum
    that is NaN everywhere gives NaN results.
    Returns (derived values, number of NaN flux points, tail / total flux)."""
    all_params, _ = utils.get_all_parametres(re_params.dictionary)
    p = namedtuple("params", all_params)(*theta)
    dist = args_instance.dist
    D = dist * PARSEC

    if re_params.samplemode == "mcmc":
        r2d2, logg = p.r2d2, p.logg
    elif re_params.samplemode == "multinest":
        M = p.M
        R = p.R * 69911e3                       # as test_module.modelspec
        logg = np.log10(100. * G_NEWTON * M * M_JUP / R**2)
        r2d2 = R**2 / D**2
        args_instance = copy(args_instance)     # no random distance in modelspec
        args_instance.dist_err = 0.0
    else:
        raise ValueError("unsupported samplemode " + str(re_params.samplemode))

    spec = test_module.modelspec(theta, re_params, args_instance, 0)[0]
    order = np.argsort(spec[0])
    wave, flux = spec[0, order], np.array(spec[1, order], dtype=float)
    bad = ~np.isfinite(flux)
    if bad.all():
        return np.full(len(DERIVED), np.nan), int(bad.sum()), np.nan
    flux[bad] = 0.0
    fbol, tail, teff = bolometric_flux(wave, flux, r2d2, tail_window)   # W m-2 at the observer
    surface = fbol / r2d2                       # W m-2 at the surface

    if re_params.samplemode == "mcmc":
        calibration = 10.0 ** (-0.4 * rng.normal(0.0, sigPhot))
        D = rng.normal(dist, sigDist) * PARSEC
        R = np.sqrt(r2d2 * calibration) * D
        M = R**2 * (10.0**logg / 100.0) / (G_NEWTON * M_JUP)
    lbol = np.log10(4.0 * np.pi * R**2 * surface / L_SUN)
    return np.array([lbol, teff, R / R_JUP, M]), int(bad.sum()), tail / fbol
