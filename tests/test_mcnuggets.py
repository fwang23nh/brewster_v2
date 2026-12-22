"""mcnuggets.py / nugbits.py: driver parsing, draws from the chain, and an
end-to-end post-processing run on a small synthetic retrieval (fake line
lists covering 0.7-20 um, retrieval over 1-2.4 um)."""
import os
import pickle
import sys
import types

import numpy as np
import pytest

sys.modules.setdefault("pymultinest", types.ModuleType("pymultinest"))   # not needed here

import nugbits as nb   # noqa: E402


# ---------------------------------------------------------------- driver files

@pytest.mark.parametrize("text, runname, outdir", [
    ('RUNNAME = "W0146_P7_NC"\nOUTDIR = "/beegfs/x/"\nio.runname = RUNNAME\nio.outdir = OUTDIR\n',
     "W0146_P7_NC", "/beegfs/x/"),
    ("io_config_instance.outdir='/beegfs/car/fei/test/'\n"
     "io_config_instance.runname='V2_G570D_test'\n", "V2_G570D_test", "/beegfs/car/fei/test/"),
    ('obj = "G570D"\nbase = "/data/"\nio = utils.IOConfig(runname=obj + "_P7", outdir=f"{base}runs/")\n',
     "G570D_P7", "/data/runs/"),
    ('import os\nROOT = "/scratch"\nio.outdir = os.path.join(ROOT, "out", "")\nio.runname = "r1"\n'
     'retrieval_run.brewster_reterieval_run(re_params, model, io)\n', "r1", "/scratch/out/"),
])
def test_read_driver(tmp_path, text, runname, outdir):
    p = tmp_path / "drv.py"
    p.write_text(text)
    assert nb.read_driver(p) == {"runname": runname, "outdir": outdir}


def test_read_driver_missing(tmp_path):
    p = tmp_path / "drv.py"
    p.write_text("io.runname = some_function()\n")
    with pytest.raises(ValueError, match="runname and outdir"):
        nb.read_driver(p)


def test_generated_driver_style(tmp_path):
    """The GPU driver template defines RUNNAME/OUTDIR and assigns io.runname = RUNNAME."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tpl = os.path.join(here, "examples", "G395H_GPU", "G395H_GPU_TEMPLATE.py")
    if not os.path.exists(tpl):
        pytest.skip("no GPU template on this branch")
    assert nb.read_driver(tpl) == {"runname": "MyObject_G395H_R30K", "outdir": "/beegfs/car/bb/"}


# ---------------------------------------------------------------- chains

def _write_chain(prefix, nwalkers=6, niter=40, filled=30, ndim=3, finished=False):
    rng = np.random.default_rng(1)
    chain = np.zeros((nwalkers, niter, ndim))
    chain[:, :filled] = rng.normal(size=(nwalkers, filled, ndim)) + 5.0
    probs = np.zeros((nwalkers, niter))
    probs[:, :filled] = -rng.random((nwalkers, filled))
    if finished:
        s = types.SimpleNamespace(chain=chain[:, :filled], lnprobability=probs[:, :filled])
        pickle.dump(s, open(prefix + ".pk1", "wb"))
    else:
        pickle.dump([chain, probs], open(prefix + "_snapshot.pic", "wb"))
    return chain[:, :filled]


def test_get_samples_snapshot_ignores_padding(tmp_path):
    prefix = str(tmp_path / "run")
    chain = _write_chain(prefix)
    s, lp, info = nb.get_samples(prefix, "auto", nsamples=50, last=10, seed=3)
    assert info["niter"] == 30 and info["start"] == 20 and not info["replace"]
    assert info["source"].endswith("_snapshot.pic")
    pool = chain[:, 20:30].reshape(-1, 3)
    assert all(np.any(np.all(pool == row, axis=1)) for row in s)
    assert len({tuple(r) for r in s}) == 50                 # without replacement
    s2, _, _ = nb.get_samples(prefix, 0, nsamples=50, last=10, seed=3)
    np.testing.assert_array_equal(s, s2)                    # seeded


def test_get_samples_prefers_finished_sampler(tmp_path):
    prefix = str(tmp_path / "run")
    _write_chain(prefix)
    _write_chain(prefix, finished=True)
    _, _, info = nb.get_samples(prefix, "auto", nsamples=500, last=10)
    assert info["source"].endswith(".pk1") and info["replace"]   # 60 < 500


# ---------------------------------------------------------------- Planck tail

def _planck(wave_um, T):
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam = wave_um * 1e-6
    return 2 * h * c ** 2 / lam ** 5 / np.expm1(h * c / (lam * k * T)) * 1e-6 * np.pi  # W m-2 um-1


@pytest.mark.parametrize("T", [100., 300., 800., 2500.])
@pytest.mark.parametrize("lam", [5., 20., 60.])
def test_planck_beyond_matches_quadrature(T, lam):
    from scipy.integrate import quad
    x = nb.HC_K / (lam * T)
    g = quad(lambda u: u ** 3 / np.expm1(u) if u > 0 else 0.0, 0, x,
             epsabs=0, epsrel=1e-13, limit=500)[0]
    assert nb._planck_beyond(lam, T) == pytest.approx((T / nb.HC_K) ** 4 * g, rel=1e-10)


def test_planck_tail_exact_for_a_blackbody_at_its_temperature():
    wave = np.linspace(1.0, 20.0, 20000)
    f = 2.5e-20 * _planck(wave, 450.)          # any dilution
    from scipy.integrate import quad
    true_tail = quad(lambda l: 2.5e-20 * _planck(l, 450.), 20.0, 2000.0, limit=500)[0]
    assert nb.planck_tail(wave, f, 450., 0.5) == pytest.approx(true_tail, rel=1e-6)


@pytest.mark.parametrize("T, teff_no_tail", [(250., None), (300., 278.0), (450., None), (800., 794.7)])
def test_bolometric_flux_recovers_blackbody_teff(T, teff_no_tail):
    """A diluted blackbody over 0.7-20 um: integrating gives too low a Teff,
    the self-consistent Planck tail gives back its temperature."""
    wave = 0.7 * np.exp(np.arange(int(3000 * np.log(20 / 0.7)) + 1) / 3000.)
    r2d2 = 3e-20
    f = r2d2 * _planck(wave, T)
    fbol, tail, teff = nb.bolometric_flux(wave, f, r2d2, None)
    assert tail == 0.0
    if teff_no_tail:
        assert teff == pytest.approx(teff_no_tail, abs=0.5)
    fbol, tail, teff = nb.bolometric_flux(wave, f, r2d2, 0.5)
    assert teff == pytest.approx(T, rel=2e-5)
    assert fbol == pytest.approx(r2d2 * 5.670367e-8 * T ** 4, rel=1e-4)
    assert teff == pytest.approx((fbol / r2d2 / 5.670367e-8) ** 0.25, rel=1e-8)


# ---------------------------------------------------------------- end to end

R_FAKE = 300.0


def _fake_linelists(d, gases=("h2o", "ch4")):
    """Gas list + .pic files in Brewster's format, 0.65-25 um at R = 300."""
    wl = 0.65 * np.exp(np.arange(int(R_FAKE * np.log(25 / 0.65))) / R_FAKE)
    wavenum = np.sort(1e4 / wl)
    press = np.logspace(-4.5, 2.6, 6)
    temps = np.array([75., 300., 700., 1500., 3000.], dtype="float32")   # as the real files
    rng = np.random.default_rng(2)
    with open(d / "xlist.dat", "w") as f:
        for k, (g, m) in enumerate(zip(gases, (18.01528, 16.04276))):
            sig = 10 ** (-22 + 2 * np.sin(wavenum / (60. + 30 * k)) + rng.normal(0, .3, wavenum.size))
            ll = np.broadcast_to(sig, (press.size, temps.size, wavenum.size)) \
                * (1 + 0.1 * np.arange(temps.size))[None, :, None]
            pickle.dump((wavenum, press, temps, np.ascontiguousarray(ll)), open(d / f"{g}.pic", "wb"))
            f.write(f"{k + 1} {g} {m} {g}.pic\n")


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    import settings
    import utils
    d = tmp_path_factory.mktemp("nug")
    _fake_linelists(d)
    wl = np.linspace(1.0, 2.4, 300)
    obspec = np.asfortranarray(np.vstack([wl, np.full(wl.size, 1e-16), np.full(wl.size, 1e-18)]))
    inst = utils.Instrument(wavelength_range=[0.95, 2.45], R_file=None, obspec=obspec, fwhm=2.0)
    rp = utils.Retrieval_params(samplemode="mcmc", chemeq=0, gaslist=["h2o", "ch4"],
                                gastype_list=["U", "U"], do_fudge=1, ptype=7, do_clouds=0,
                                npatches=1, cloud_name=["clear"], cloud_type=["None"],
                                cloudpatch_index=[[1]], particle_dis=["None"],
                                instrument=inst, vrad=False, vsini=False, fwhm=2.0)
    model = utils.ModelConfig("mcmc", 1, cloudpath=None)
    model.dist, model.dist_err = 10.0, 0.5
    model.xlist, model.xpath = str(d / "xlist.dat"), str(d) + "/"
    model.do_bff = 0
    model.update_dictionary()
    io = utils.IOConfig()
    io.outdir, io.runname = str(d) + "/", "fake_P7"
    io.update_dictionary()
    args = utils.ArgsGen(rp, model, inst, obspec)
    settings.init(args)
    # as retrieval_run writes them
    pickle.dump(args, open(d / "fake_P7_runargs.pic", "wb"))
    pickle.dump({"re_params": rp, "model_config": model, "io_config": io},
                open(d / "fake_P7_configs.pic", "wb"))
    names = utils.get_all_parametres(rp.dictionary)[0]
    base = dict(h2o=-3.3, ch4=-3.5, logg=5.0, r2d2=(71492e3 / (10 * 3.086e16)) ** 2,
                dlambda=0.0, Tint=700., alpha=1.5, lndelta=0.0, T1=300., T2=400., T3=500.)
    theta0 = np.array([base.get(n, -33.0) for n in names])     # tolerance parameters
    nw, ni = 4, 12
    chain = np.broadcast_to(theta0, (nw, ni, len(names))).copy()
    rng = np.random.default_rng(5)
    for n, s in (("h2o", .05), ("logg", .05), ("Tint", 20.)):
        chain[..., names.index(n)] += rng.normal(0, s, (nw, ni))
    pickle.dump([chain, np.full((nw, ni), -1.0)], open(d / "fake_P7_snapshot.pic", "wb"))
    (d / "fake_P7.py").write_text(f'RUNNAME = "fake_P7"\nOUTDIR = "{d}/"\n'
                                  "io.runname = RUNNAME\nio.outdir = OUTDIR\n")
    return d, names


def _run(argv):
    import mcnuggets
    mcnuggets.main(argv)


def test_postprocessing_end_to_end(synthetic_run):
    d, names = synthetic_run
    _run([str(d / "fake_P7.py"), "--nsamples", "5", "--w1", "0.8", "--w2", "15",
          "--sigphot", "0", "--sigdist", "0"])
    out = pickle.load(open(d / "fake_P7_postprod.pk1", "rb"))
    assert out.shape == (5, len(names) + 4)
    theta, (lbol, teff, R, M) = out[:, :len(names)], out[:, len(names):].T
    assert np.all(np.isfinite(out)) and np.all(teff > 100) and np.all(teff < 3000)
    r2d2 = theta[:, names.index("r2d2")]
    logg = theta[:, names.index("logg")]
    # no distance / calibration noise: R from R2/D2 and D, M from g and R, L = 4 pi R^2 sigma T^4
    np.testing.assert_allclose(R, np.sqrt(r2d2) * 10 * 3.086e16 / 71492e3, rtol=1e-12)
    np.testing.assert_allclose(M, (R * 71492e3) ** 2 * 10 ** logg / 100 / 6.67e-11 / 1.898e27, rtol=1e-12)
    L = 4 * np.pi * (R * 71492e3) ** 2 * 5.670367e-8 * teff ** 4 / 3.828e26
    np.testing.assert_allclose(lbol, np.log10(L), rtol=1e-12)


def test_wider_range_gives_more_flux(synthetic_run):
    """Teff from 0.8-15 um > Teff from 1.0-2.4 um (same draws, same seed)."""
    d, names = synthetic_run
    common = [str(d / "fake_P7.py"), "--nsamples", "3", "--sigphot", "0", "--sigdist", "0", "--no-tail"]
    _run(common + ["--w1", "1.0", "--w2", "2.4", "--out", str(d / "narrow.pk1")])
    _run(common + ["--w1", "0.8", "--w2", "15", "--out", str(d / "wide.pk1")])
    narrow = pickle.load(open(d / "narrow.pk1", "rb"))
    wide = pickle.load(open(d / "wide.pk1", "rb"))
    np.testing.assert_array_equal(narrow[:, :len(names)], wide[:, :len(names)])
    assert np.all(wide[:, -3] > narrow[:, -3])


def test_noise_is_reproducible_and_used(synthetic_run):
    d, names = synthetic_run
    args = [str(d / "fake_P7.py"), "--nsamples", "4", "--w1", "0.8", "--w2", "15"]
    _run(args + ["--out", str(d / "a.pk1")])
    _run(args + ["--out", str(d / "b.pk1")])
    _run(args + ["--out", str(d / "c.pk1"), "--sigphot", "0", "--sigdist", "0"])
    a, b, c = (pickle.load(open(d / f"{x}.pk1", "rb")) for x in "abc")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a[:, -3], c[:, -3], rtol=1e-12)     # Teff: no noise
    assert not np.allclose(a[:, -2], c[:, -2])                      # R: distance + calibration


def test_tail_raises_teff_only_by_the_tail(synthetic_run):
    d, names = synthetic_run
    args = [str(d / "fake_P7.py"), "--nsamples", "3", "--w1", "0.8", "--w2", "15",
            "--sigphot", "0", "--sigdist", "0"]
    _run(args + ["--out", str(d / "tail.pk1")])
    _run(args + ["--out", str(d / "notail.pk1"), "--no-tail"])
    t = pickle.load(open(d / "tail.pk1", "rb"))
    n = pickle.load(open(d / "notail.pk1", "rb"))
    np.testing.assert_array_equal(t[:, :len(names)], n[:, :len(names)])
    np.testing.assert_array_equal(t[:, -2:], n[:, -2:])                 # R, M unchanged
    assert np.all(t[:, -3] > n[:, -3]) and np.all(t[:, -3] < 1.05 * n[:, -3])


def test_several_runs_share_one_load(synthetic_run, capsys):
    """Two runs (and one without files) in one call: one line-list load, same
    results as separate calls, the missing run skipped."""
    import shutil
    d, names = synthetic_run
    for suffix in ("_runargs.pic", "_configs.pic", "_snapshot.pic"):
        shutil.copy(d / f"fake_P7{suffix}", d / f"fake2_P7{suffix}")
    (d / "fake2_P7.py").write_text(f'io.runname = "fake2_P7"\nio.outdir = "{d}/"\n')
    (d / "gone_P7.py").write_text(f'io.runname = "gone_P7"\nio.outdir = "{d}/"\n')
    common = ["--nsamples", "4", "--w1", "0.8", "--w2", "15"]
    _run([str(d / "fake_P7.py")] + common + ["--out", str(d / "single.pk1")])
    capsys.readouterr()
    _run([str(d / "fake_P7.py"), str(d / "gone_P7.py"), str(d / "fake2_P7.py")] + common)
    out = capsys.readouterr().out
    assert out.count("loading line lists") == 1
    assert "SKIPPED gone_P7" in out and "done: 2 of 3 runs; skipped: gone_P7" in out
    single = pickle.load(open(d / "single.pk1", "rb"))
    for run in ("fake_P7", "fake2_P7"):
        np.testing.assert_array_equal(pickle.load(open(d / f"{run}_postprod.pk1", "rb")), single)


def test_range_outside_line_lists(synthetic_run):
    d, _ = synthetic_run
    with pytest.raises(ValueError, match="only cover"):
        _run([str(d / "fake_P7.py"), "--nsamples", "2", "--w1", "0.8", "--w2", "40"])
