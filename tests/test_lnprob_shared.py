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
    monkeypatch.setattr(test_module, "_SLOW_CALL_S", 1e30)   # no step timers here
    monkeypatch.setenv("BREWSTER_CALL_STATS", "4")
    out = [test_module.lnprob_shared(np.array([x])) for x in (1, -1, 1, 1)]
    assert out == [-1.0, -np.inf, -1.0, -1.0]
    assert seen == ["RP"] * 4
    line = capsys.readouterr().out
    assert "4 calls, 75% passed the prior" in line and "last 4: 75% passed" in line


def test_retrieval_run_does_not_send_re_params():
    import inspect
    import retrieval_run
    src = inspect.getsource(retrieval_run)
    assert "test_module.lnprob_shared,pool=ChunkedPool(pool)" in src
    assert "args=(re_params,)" not in src


class _SerialPool:
    size = 15

    def __init__(self):
        self.messages = 0

    def map(self, f, tasks):
        tasks = list(tasks)
        self.messages += len(tasks)
        return [f(t) for t in tasks]


def test_chunked_pool_order_and_messages(monkeypatch):
    import retrieval_run
    monkeypatch.setenv("BREWSTER_POOL_CHUNK", "0")       # automatic
    inner = _SerialPool()
    pool = retrieval_run.ChunkedPool(inner)
    out = pool.map(lambda x: x * x, range(216))
    assert out == [x * x for x in range(216)]
    assert pool.chunk_size(216) == 3 and inner.messages == 72
    monkeypatch.delenv("BREWSTER_POOL_CHUNK")             # default: 1 walker per task
    inner1 = _SerialPool()
    assert retrieval_run.ChunkedPool(inner1).map(str, range(5)) == list("01234")
    assert inner1.messages == 5


def test_chunked_pool_with_emcee():
    import emcee
    import retrieval_run
    rng = np.random.default_rng(0)
    p0 = rng.normal(size=(32, 3))

    def lp(x):
        return -0.5 * np.sum(x ** 2)
    a = emcee.EnsembleSampler(32, 3, lp, pool=retrieval_run.ChunkedPool(_SerialPool(), 5))
    b = emcee.EnsembleSampler(32, 3, lp)
    a.random_state = b.random_state = np.random.RandomState(1).get_state()
    a.run_mcmc(p0, 20)
    b.run_mcmc(p0, 20)
    np.testing.assert_array_equal(a.get_chain(), b.get_chain())
