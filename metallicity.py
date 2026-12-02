"""Metallicity [M/H] from retrieved gas abundances, and an optional prior on it.

Used when ``Retrieval_params(..., MHprior=True)``. As in Brewster V1
(testkit_MHprior.py), with free chemistry:

* the number of atoms of each chosen element (default C, O and S) per
  molecule of gas is summed over the retrieved gases,
* oxygen is corrected for the fraction lost to condensates ("rainout"):
  O -> O + 0.371 C (V1's correction; ``O_rainout=None`` turns it off),
* each element's abundance relative to hydrogen, n_X / n_H with
  n_H = 2 f_H2 and f_H2 = 0.84 (1 - sum of gas VMRs), is summed, and
* [M/H] = log10( sum_X (n_X / n_H) / sum_X (n_X / n_H)_sun ).

The prior on [M/H] is a skew-normal matching the solar-neighbourhood
metallicity distribution from APOGEE (Hayden et al. 2015,
ApJ 808, 132): mean 0.01, standard deviation 0.2, skewness -0.53 (V1's
values; ``distribution=(mean, sigma, skewness)`` to change them).
With chemical equilibrium the prior applies to the retrieved [M/H] directly.

Which gases count: gas names must be case-correct chemical formulae
(``H2O``, ``CH4``, ``CO``, ``FeH``, ``K``; a trailing ``+``/``-`` charge is
allowed). Names starting with ``iso_`` (minor isotopologues) are left out,
so each element is counted once from its main isotopologue. Any other name
(``h2o``, ``co`` -- cobalt? --, ``CH3D``, ``13CO``) stops the set-up with an
error listing them, unless its formula is given in ``gases={'name':
'formula'}`` (``None`` there leaves a gas out). Tied gases such as the
alkali key ``K_Na`` are allowed only if none of the chosen elements is in
them.

Solar reference abundances: by default those V1 used, "Lodders+2010"
A(C) = 8.44, A(O) = 8.78, A(S) = 7.17 (A(X) = log10(n_X/n_H) + 12). Other
elements, or other values, can be given as ``elements=['C', 'O', 'S', 'N']``
(values from the table below) or ``elements={'C': 8.43, 'O': 8.69}``.
"""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.special import log_ndtr

# A(X) = log10(n_X / n_H) + 12. C, O, S as used in Brewster V1
# (testkit_MHprior.py, "Lodders+2010"). Other elements need user values.
LODDERS2010_V1 = {'C': 8.44, 'O': 8.78, 'S': 7.17}
DEFAULT_ELEMENTS = ('C', 'O', 'S')

# V1 defaults
APOGEE_SOLAR_NEIGHBOURHOOD = (0.01, 0.2, -0.53)     # mean, sigma, skewness
O_RAINOUT_V1 = 0.371
H2_FRACTION = 0.84                                   # f_H2 / (f_H2 + f_He)

_SYMBOLS = """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co
Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs
Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi
Po At Rn Fr Ra Ac Th Pa U""".split()
ELEMENT_SYMBOLS = frozenset(_SYMBOLS)

_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(formula):
    """Element counts of a standard (case-sensitive) formula, e.g. 'SiH4'."""
    formula = formula.strip()
    pos, counts = 0, {}
    for m in _TOKEN.finditer(formula):
        if m.start() != pos:
            break
        el, n = m.group(1), m.group(2)
        if el not in ELEMENT_SYMBOLS:
            raise ValueError(f"{el!r} in {formula!r} is not an element")
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
        pos = m.end()
    if pos != len(formula) or not counts:
        raise ValueError(f"{formula!r} is not a case-correct chemical formula")
    return counts


def gas_composition(name, gases=None):
    """(element counts, note) for a gas name; counts is None for a gas left
    out (iso_ prefix, or None in ``gases``). Raises ValueError for a name
    that isn't a case-correct chemical formula."""
    gases = gases or {}
    if name in gases:
        f = gases[name]
        return (None, "left out (MHprior_gases)") if f is None else (parse_formula(f), f"formula {f} (MHprior_gases)")
    if name.startswith('iso_'):
        return None, "iso_ (minor isotopologue): left out"
    return parse_formula(name.rstrip('+-')), name


class SkewNormalPrior:
    """Skew-normal prior on [M/H] given as (mean, sigma, skewness)."""

    def __init__(self, distribution=None):
        mean, sigma, skew = distribution or APOGEE_SOLAR_NEIGHBOURHOOD
        self.distribution = (mean, sigma, skew)
        self.a, self.loc, self.scale = skewnorm_parameters(mean, sigma, skew)

    def logpdf(self, mh):
        """log of scipy.stats.skewnorm(a, loc, scale).pdf(mh)."""
        if not np.isfinite(mh):
            return -np.inf
        z = (mh - self.loc) / self.scale
        return (math.log(2.0) - 0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
                + float(log_ndtr(self.a * z)) - math.log(self.scale))


class MetallicityPrior(SkewNormalPrior):
    """[M/H] from the retrieved gas VMRs, and its log-prior."""

    def __init__(self, gas_keys, elements=None, gases=None,
                 distribution=None, O_rainout=O_RAINOUT_V1):
        if elements is None:
            elements = {e: LODDERS2010_V1[e] for e in DEFAULT_ELEMENTS}
        elif not isinstance(elements, dict):
            missing = [e for e in elements if e not in LODDERS2010_V1]
            if missing:
                raise ValueError(
                    f"No built-in solar value for {missing}; give them as "
                    f"MHprior_elements={{'C': 8.44, ..., {missing[0]!r}: A}} (A = log eps, H = 12)")
            elements = {e: LODDERS2010_V1[e] for e in elements}
        for e in elements:
            if e not in ELEMENT_SYMBOLS or e in ('H', 'He'):
                raise ValueError(f"{e!r} can't be used for the metallicity")
        self.elements = dict(elements)
        self.gas_keys = list(gas_keys)
        self.O_rainout = O_rainout or 0.0
        self.notes = {}
        el = list(self.elements)
        self.counts = np.zeros((len(self.gas_keys), len(el)))
        bad = []
        for i, g in enumerate(self.gas_keys):
            try:
                if '_' in g and not g.startswith('iso_') and g not in (gases or {}):
                    # tied gases (e.g. the alkali key K_Na): one VMR for several
                    # species, so they mustn't contain the chosen elements
                    parts = [parse_formula(x) for x in g.split('_')]
                    if any(e in p for p in parts for e in el):
                        raise ValueError(f"tied gases {g} contain {el}")
                    comp, note = None, "tied gases (no " + "/".join(el) + "): left out"
                else:
                    comp, note = gas_composition(g, gases)
            except ValueError as exc:
                bad.append(f"{g!r} ({exc})")
                continue
            self.notes[g] = note
            if comp:
                for j, e in enumerate(el):
                    self.counts[i, j] = comp.get(e, 0)
        if bad:
            raise ValueError(
                "For the metallicity prior, gas names must be case-correct chemical "
                "formulae (e.g. H2O, CH4, CO, FeH, K), or start with iso_ to be left "
                "out. Not readable: " + "; ".join(bad) + ". Rename them in the gas "
                "list, or give MHprior_gases={'name': 'formula' or None}.")
        for j, e in enumerate(el):
            if not self.counts[:, j].any():
                raise ValueError(
                    f"No gas in the gas list contains {e} (main isotopologues only), so "
                    f"[M/H] can't use it. Gases: {self.notes}")
        self.solar = np.array([10.0 ** (self.elements[e] - 12.0) for e in el])
        self._iC = el.index('C') if 'C' in el else None
        self._iO = el.index('O') if 'O' in el else None
        super().__init__(distribution)

    def metallicity(self, logvmr):
        """[M/H] for log10 VMRs in the order of gas_keys."""
        vmr = 10.0 ** np.asarray(logvmr, dtype=float)
        n = vmr @ self.counts
        if self.O_rainout and self._iC is not None and self._iO is not None:
            n[self._iO] = n[self._iO] + self.O_rainout * n[self._iC]
        fH = 2.0 * H2_FRACTION * (1.0 - vmr.sum())
        if fH <= 0:
            return np.nan
        return math.log10(np.sum(n / fH) / np.sum(self.solar))

    def logprior(self, logvmr):
        return self.logpdf(self.metallicity(logvmr))

    def summary(self):
        el = list(self.elements)
        lines = ["Metallicity prior: [M/H] from "
                 + ", ".join(f"{e} (A={self.elements[e]})" for e in el)
                 + (f"; O + {self.O_rainout} C for rainout" if self.O_rainout and 'C' in el and 'O' in el else "")
                 + "; skew-normal mean %.3g, sigma %.3g, skewness %.3g" % self.distribution]
        for i, g in enumerate(self.gas_keys):
            used = [f"{int(c) if c == int(c) else c}{e}" for e, c in zip(el, self.counts[i]) if c]
            lines.append(f"  {g:14s} {self.notes[g]:40s} -> {', '.join(used) if used else '-'}")
        return "\n".join(lines)


def skewnorm_parameters(mean, sigma, skew):
    """scipy.stats.skewnorm (a, loc, scale) with this mean, standard
    deviation and skewness (as in V1; |skewness| must be < ~0.995)."""
    if skew == 0:
        return 0.0, mean, sigma
    abs_skew = abs(skew)
    num = np.pi / 2
    denom = 1 + (np.pi / 2) * ((4 - np.pi) / (2 * abs_skew)) ** (2 / 3)
    delta = np.sign(skew) * np.sqrt(num / denom)
    a = delta / np.sqrt(1 - delta ** 2)
    omega = sigma / np.sqrt(1 - (2 * delta ** 2) / np.pi)
    xi = mean - omega * delta * np.sqrt(2 / np.pi)
    return float(a), float(xi), float(omega)


def log_prior(re_params, params_instance):
    """The metallicity log-prior for a parameter set (0 when MHprior is off)."""
    prior = getattr(re_params, 'mh_prior', None)
    if not getattr(re_params, 'MHprior', False) or prior is None:
        return 0.0
    if isinstance(prior, MetallicityPrior):
        return prior.logprior([getattr(params_instance, k) for k in prior.gas_keys])
    return prior.logpdf(params_instance.mh)          # chemical equilibrium
