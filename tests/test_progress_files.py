"""emcee progress files are written at the scheduled iterations only."""

import pickle
import re
import sys
import types

import numpy as np
import pytest

emcee = pytest.importorskip("emcee")
sys.modules.setdefault("pymultinest", types.ModuleType("pymultinest"))   # not needed here
import retrieval_run as rr  # noqa: E402


def test_schedule():
    due = [k for k in range(1, 30001) if rr.progress_report_due(k)]
    assert due[:12] == list(range(1, 11)) + [100, 200]
    assert [k for k in due if 10 < k < 1000] == list(range(100, 1000, 100))
    assert [k for k in due if k >= 1000] == sorted(k for k in rr.SNAPSHOT_ITERATIONS if 1000 <= k <= 30000)
    assert len(due) == 10 + 9 + 30          # 30 snapshots from 1000 to 30000


def test_run_sampler_writes_progress_and_snapshots(tmp_path):
    rng = np.random.default_rng(0)
    nwalkers, ndim, niter = 8, 2, 1550
    sampler = emcee.EnsembleSampler(nwalkers, ndim, lambda x: -0.5 * np.sum(x**2))
    io = types.SimpleNamespace(rfile=str(tmp_path / "runtimes.dat"),
                               statfile=str(tmp_path / "status_ball.txt"),
                               outdir=str(tmp_path) + "/", picdump="snapshot.pic",
                               chaindump=str(tmp_path / "last_nc.pic"))
    args = types.SimpleNamespace(obspec=np.zeros((3, 30)))
    open(io.rfile, "w").close()
    rr.run_sampler(sampler, rng.normal(size=(nwalkers, ndim)), niter, io, args)

    text = open(io.rfile).read()
    singles = re.findall(r"\*{5}TIME FOR CYCLE\*{5}\n([0-9.eE+-]+)", text)
    means = re.findall(r"\*{5}MEAN TIME PER CYCLE, CYCLES (\d+)-(\d+)\*{5}\n([0-9.eE+-]+)", text)
    assert len(singles) == 10
    spans = [(int(a), int(b)) for a, b, _ in means]
    assert spans == ([(11, 100)] + [(i + 1, i + 100) for i in range(100, 1000, 100)]
                     + [(1001, 1500), (1501, 1550)])
    status = open(io.statfile).read()
    assert status.startswith("****Iteration*****1550")
    chain, lnprob = pickle.load(open(tmp_path / "snapshot.pic", "rb"))
    assert chain.shape == (nwalkers, 1500, ndim)                 # last snapshot at 1500
    assert pickle.load(open(io.chaindump, "rb")).shape == (nwalkers, ndim)
