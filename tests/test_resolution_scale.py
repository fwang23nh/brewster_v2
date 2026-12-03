"""Retrieval_params(retrieve_resolution=True): the resolution_scale parameter."""
import types

import numpy as np
import pytest
from scipy import stats

import specops
import utils
from Priors import Priors, truncated_gaussian_prior
from tests.test_cloud_grid import _make_args
from tests.test_inversion_prior import _theta


def _names(args):
    return utils.get_all_parametres(args.re_params.dictionary)[0]


def test_off_by_default(monkeypatch):
    args, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'])
    assert 'resolution_scale' not in _names(args)


def test_parameter_and_default_prior(monkeypatch):
    args, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'], retrieve_resolution=True)
    assert 'resolution_scale' in _names(args)
    entry = args.re_params.dictionary['refinement_params']['params']['resolution_scale']
    assert entry['MC_init_dis'] == ['truncated_gaussian', 1.0, 0.05]
    assert entry['MC_prior_range'] == [3, 3]
    assert entry['Multinest_prior'] == ['truncated_gaussian', 1.0, 0.05, 3, 3]


def test_mcmc_log_prior_is_truncated_gaussian(monkeypatch):
    kw = dict(retrieve_resolution=True)
    args, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'], **kw)
    rp = args.re_params
    lp = {}
    for s in (1.0, 1.06, 0.851, 1.149, 0.849, 1.151):
        lp[s] = Priors(_theta(args, rp, 300., 400., 500.,
                              extra=dict(resolution_scale=s)), rp, args).priors
    trunc = stats.truncnorm(-3, 3, loc=1.0, scale=0.05)
    assert lp[1.06] - lp[1.0] == pytest.approx(trunc.logpdf(1.06) - trunc.logpdf(1.0))
    assert np.isfinite(lp[0.851]) and np.isfinite(lp[1.149])
    assert lp[0.849] == -np.inf and lp[1.151] == -np.inf


def test_custom_prior_and_validation(monkeypatch):
    args, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'], retrieve_resolution=True,
                            resolution_prior=(1.1, 0.02, 2))
    entry = args.re_params.dictionary['refinement_params']['params']['resolution_scale']
    assert entry['Multinest_prior'] == ['truncated_gaussian', 1.1, 0.02, 2, 2]
    with pytest.raises(ValueError, match="positive"):
        _make_args(monkeypatch, ['KCl_WS15.mieff'], retrieve_resolution=True,
                   resolution_prior=(1.0, 0.5, 3))


def test_walkers_fill_the_truncated_gaussian(monkeypatch):
    args, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'], retrieve_resolution=True)
    rp = args.re_params
    names = _names(args)
    i = names.index('resolution_scale')
    # The tolerance's 'customized' start is filled in by retrieval_run; use a
    # fixed valid value here. Rejected walkers are redrawn as whole vectors,
    # which doesn't bias resolution_scale (drawn independently).
    dic = rp.dictionary
    tol = dic['refinement_params']['params']['tolerance_parameter_1']
    tol['MC_init_dis'] = ['normal', -33.5, 0.0]
    # Joint-prior checks are tested elsewhere; accept every in-range vector.
    import Priors as priors_module
    monkeypatch.setattr(priors_module, "Priors",
                        lambda *a, **k: types.SimpleNamespace(priors=0.0, post_check_info=""))
    model = types.SimpleNamespace(nwalkers=4000, ndim=len(names))
    np.random.seed(3)
    p0 = utils.MC_P0_gen(dic, model, args)
    x = p0[:, i]
    assert x.min() >= 0.85 and x.max() <= 1.15
    assert abs(x.mean() - 1.0) < 0.004
    assert stats.kstest(x, stats.truncnorm(-3, 3, loc=1.0, scale=0.05).cdf).pvalue > 0.01


def test_multinest_transform():
    assert truncated_gaussian_prior(0.5, 1.0, 0.05, 3, 3) == pytest.approx(1.0)
    assert truncated_gaussian_prior(0.0, 1.0, 0.05, 3, 3) == pytest.approx(0.85)
    assert truncated_gaussian_prior(1.0, 1.0, 0.05, 3, 3) == pytest.approx(1.15)


def _proc(monkeypatch, args, names, values):
    monkeypatch.setattr(utils, "get_all_parametres", lambda d: (names, values))
    rp = types.SimpleNamespace(dictionary={})
    model = np.vstack((np.linspace(1.0, 2.0, 4000),
                       1.0 + 0.5 * np.sin(np.linspace(0, 200, 4000))))
    return specops.proc_spec(model, values, rp, args, do_scales=False,
                             do_shift=False, do_conv=True)[1]


def test_rfile_convolution_uses_scaled_R(monkeypatch):
    obs_wl = np.linspace(1.1, 1.9, 300)
    obspec = np.vstack((obs_wl, np.ones(300), np.ones(300)))
    conv = np.where(obs_wl < 1.5, 0, 1)

    def args(R):
        return types.SimpleNamespace(fwhm=None, obspec=obspec, R=R,
                                     logf_flag=np.ones(300), scales=np.zeros(300),
                                     conv_mode=conv, backend="fortran")
    R = np.full(300, 300.0)
    scaled = _proc(monkeypatch, args(R), ['resolution_scale'], [1.2])
    direct = _proc(monkeypatch, args(np.where(conv == 0, 1.2 * R, R)), ['x'], [0.0])
    unscaled = _proc(monkeypatch, args(R), ['x'], [0.0])
    np.testing.assert_allclose(scaled, direct, rtol=0, atol=1e-14)
    assert not np.allclose(scaled[conv == 0], unscaled[conv == 0])
    np.testing.assert_array_equal(scaled[conv == 1], unscaled[conv == 1])  # binned: unchanged


def test_fwhm_convolution_divides_fwhm(monkeypatch):
    obs_wl = np.linspace(1.1, 1.9, 300)
    obspec = np.vstack((obs_wl, np.ones(300), np.ones(300)))

    def args(fwhm):
        return types.SimpleNamespace(fwhm=fwhm, obspec=obspec, backend="fortran")
    scaled = _proc(monkeypatch, args(2.2), ['resolution_scale'], [1.1])
    direct = _proc(monkeypatch, args(2.2 / 1.1), ['x'], [0.0])
    np.testing.assert_array_equal(scaled, direct)
