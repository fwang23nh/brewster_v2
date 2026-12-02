"""ModelConfig.allow_inversion switches the T-P type 7 no-inversion prior."""

import numpy as np
import pytest

import utils
from Priors import Priors
from tests.test_cloud_grid import _make_args


def _theta(args, rp, T1, T2, T3, extra=None):
    names, _ = utils.get_all_parametres(rp.dictionary)
    r2d2 = (71492e3)**2 / (args.dist * 3.086e16)**2 * 0.8
    vals = dict(h2o=-3.3, logg=5.0, r2d2=r2d2, dlambda=0.0, tolerance_parameter_1=-33.5,
                Tint=700.0, alpha=1.5, lndelta=0.0, T1=T1, T2=T2, T3=T3,
                tau_mcs_KCl_WS15=5.0, logp_mcs_KCl_WS15=0.0, dp_mcs_KCl_WS15=0.5,
                hansen_a_mcs_KCl_WS15=-1.0, hansen_b_mcs_KCl_WS15=0.3)
    vals.update(extra or {})
    return [vals[n] for n in names]


@pytest.mark.parametrize("allow", [False, True])
def test_inversion_prior_switch(monkeypatch, allow):
    args, _, _ = _make_args(monkeypatch, ['KCl_WS15.mieff'])
    rp = args.re_params
    args.allow_inversion = allow
    normal = Priors(_theta(args, rp, 300.0, 400.0, 500.0), rp, args).priors
    inverted = Priors(_theta(args, rp, 500.0, 400.0, 300.0), rp, args).priors
    assert np.isfinite(normal)                      # allowed either way
    assert np.isfinite(inverted) == allow           # only with allow_inversion


def test_default_is_no_inversion_and_old_configs_work():
    m = utils.ModelConfig('mcmc', 1)
    assert m.allow_inversion is False
    del m.allow_inversion                           # as in an old pickled config
    assert getattr(m, "allow_inversion", False) is False
