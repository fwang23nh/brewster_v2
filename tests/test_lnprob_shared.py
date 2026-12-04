"""test_module.lnprob_shared: re_params from settings, call statistics."""
import numpy as np

import settings
import test_module


def test_uses_settings_re_params_and_counts(monkeypatch, capsys):
    seen = []

    def fake_lnprob(theta, re_params):
        seen.append(re_params)
        test_module._LAST_PRIOR_OK = theta[0] > 0
        return -1.0 if theta[0] > 0 else -np.inf

    monkeypatch.setattr(test_module, "lnprob", fake_lnprob)
    monkeypatch.setattr(settings, "re_params", "RP", raising=False)
    monkeypatch.setattr(test_module, "_STATS", None)
    monkeypatch.setenv("BREWSTER_CALL_STATS", "4")
    out = [test_module.lnprob_shared(np.array([x])) for x in (1, -1, 1, 1)]
    assert out == [-1.0, -np.inf, -1.0, -1.0]
    assert seen == ["RP"] * 4
    line = capsys.readouterr().out
    assert "4 calls, 75% passed the prior" in line


def test_retrieval_run_does_not_send_re_params():
    import inspect
    import retrieval_run
    src = inspect.getsource(retrieval_run)
    assert "test_module.lnprob_shared,pool=pool" in src
    assert "args=(re_params,)" not in src
