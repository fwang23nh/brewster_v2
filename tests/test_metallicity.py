"""Metallicity prior (Retrieval_params(MHprior=True)), against Brewster V1."""

import numpy as np
import pytest
from scipy import stats

import metallicity as M
from Priors import Priors
from tests.test_cloud_grid import _make_args

W0415_NEW = ['H2O', 'CH4', 'iso_12CH3D', 'CO', 'iso_13CO', 'CO2', 'NH3', 'H2S', 'PH3']


@pytest.mark.parametrize("name, formula", [
    ("H2O", {"H": 2, "O": 1}), ("CH4", {"C": 1, "H": 4}), ("CO", {"C": 1, "O": 1}),
    ("CS", {"C": 1, "S": 1}), ("Cs", {"Cs": 1}), ("FeH", {"Fe": 1, "H": 1}),
    ("SiH4", {"Si": 1, "H": 4}), ("LiCl", {"Li": 1, "Cl": 1}), ("C2H6", {"C": 2, "H": 6}),
    ("K", {"K": 1}), ("H3+", {"H": 3})])
def test_case_correct_formulae(name, formula):
    assert M.gas_composition(name)[0] == formula


@pytest.mark.parametrize("name", ["iso_13CO", "iso_12C1H4", "iso_12ch3D", "iso_anything"])
def test_iso_prefix_left_out(name):
    assert M.gas_composition(name)[0] is None


@pytest.mark.parametrize("name", ["h2o", "co", "ch4", "CH3D", "13CO", "Ch4", "XyZ"])
def test_other_names_are_errors(name):
    with pytest.raises(ValueError):
        M.gas_composition(name)


def test_error_lists_all_bad_names_and_override_works():
    with pytest.raises(ValueError, match="'h2o'.*'co'"):
        M.MetallicityPrior(['h2o', 'CH4', 'co', 'CO2', 'H2S', 'iso_13CO'])
    p = M.MetallicityPrior(['h2o', 'CH4', 'co', 'CO2', 'H2S'], gases={'h2o': 'H2O', 'co': 'CO'})
    assert p.counts.sum() > 0


def test_tied_gases():
    p = M.MetallicityPrior(['H2O', 'CH4', 'H2S', 'K_Na'])
    assert not p.counts[3].any()
    with pytest.raises(ValueError, match="tied"):
        M.MetallicityPrior(['H2O', 'CH4', 'H2S', 'CO_CO2'])


def _v1_mh(h2o, ch4, co12, co2, h2s, all_gas_sum=None):
    """testkit_MHprior.py (V1), transcribed."""
    O_obs = 10**h2o + 10**co12 + 2. * 10**co2
    C = 10**co12 + 10**co2 + 10**ch4
    S = 10**h2s
    CO_ratio = (C / O_obs) / (1 + (0.371 * (C / O_obs)))
    O = C / CO_ratio
    gas_sum = 10**h2o + 10**co12 + 10**co2 + 10**ch4 if all_gas_sum is None else all_gas_sum
    fH = 2. * (1 - gas_sum) * 0.84
    sol = 10**(8.78 - 12) + 10**(8.44 - 12) + 10**(7.17 - 12)
    return np.log10((O / fH + C / fH + S / fH) / sol)


def test_metallicity_matches_v1():
    p = M.MetallicityPrior(W0415_NEW)
    rng = np.random.default_rng(0)
    for _ in range(50):
        # around the W0415 posterior
        lv = np.array([-3.3, -3.35, -8.0, -4.85, -6.75, -7.4, -5.1, -4.7, -8.5]) + rng.normal(0, 0.3, 9)
        h2o, ch4, _, co, _, co2, _, h2s, _ = lv
        mine = p.metallicity(lv)
        # V1 summed only H2O, CO, CO2, CH4 for f_H2; with all gases it is the same formula
        assert mine == pytest.approx(_v1_mh(h2o, ch4, co, co2, h2s, all_gas_sum=np.sum(10**lv)), abs=1e-12)
        assert abs(mine - _v1_mh(h2o, ch4, co, co2, h2s)) < 1e-4


def test_prior_density_matches_v1_skewnorm():
    p = M.SkewNormalPrior()
    # V1's construction
    s = 0.53; num = np.pi / 2; den = 1 + (np.pi / 2) * ((4 - np.pi) / (2 * s))**(2 / 3)
    d = -np.sqrt(num / den); a = d / np.sqrt(1 - d**2); w = 0.2 / np.sqrt(1 - 2 * d**2 / np.pi)
    xi = 0.01 - w * d * np.sqrt(2 / np.pi)
    v1 = stats.skewnorm(a=a, loc=xi, scale=w)
    for mh in (-1.0, -0.3, 0.0, 0.2, 0.6):
        assert p.logpdf(mh) == pytest.approx(v1.logpdf(mh), abs=1e-12)
    assert v1.mean() == pytest.approx(0.01) and v1.std() == pytest.approx(0.2)


def test_elements_and_reference_values():
    p = M.MetallicityPrior(['H2O', 'CO', 'NH3'], elements={'O': 8.69, 'N': 7.83})
    assert list(p.elements) == ['O', 'N']
    with pytest.raises(ValueError, match="built-in solar value"):
        M.MetallicityPrior(['H2O', 'NH3'], elements=['O', 'N'])
    with pytest.raises(ValueError, match="contains S"):
        M.MetallicityPrior(['H2O', 'CH4', 'CO'])            # default C, O, S but no S gas


def test_prior_added_once_to_mcmc_log_prior(monkeypatch):
    kw = dict(gaslist=('H2O', 'CO'), MHprior_elements={'O': 8.78, 'C': 8.44})
    args_off, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'], **kw)
    args_on, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'], MHprior=True, **kw)
    from tests.test_inversion_prior import _theta
    out = []
    for args in (args_off, args_on):
        rp = args.re_params
        theta = _theta(args, rp, 300.0, 400.0, 500.0, extra=dict(H2O=-3.3, CO=-4.0))
        out.append(Priors(theta, rp, args).priors)
    expected = args_on.re_params.mh_prior.logprior([-3.3, -4.0])
    assert np.isfinite(out[0]) and out[1] == pytest.approx(out[0] + expected, abs=1e-12)


def test_default_is_off():
    import utils
    assert utils.Retrieval_params.__init__.__defaults__ is not None
    import inspect
    assert inspect.signature(utils.Retrieval_params).parameters['MHprior'].default is False
