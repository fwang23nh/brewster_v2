"""Post-pixelized LSF convolution (Instrument(pixelized_lsf=True))."""
import types
import warnings

import numpy as np
import pytest
from scipy import integrate

import specops
import utils


def test_pixel_edges_midpoints_ends_and_gap():
    w = np.array([1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2])
    lo, hi = specops.pixel_edges(w)
    np.testing.assert_allclose(lo, [0.95, 1.05, 1.15, 1.25, 1.95, 2.05, 2.15])
    np.testing.assert_allclose(hi, [1.05, 1.15, 1.25, 1.35, 2.05, 2.15, 2.25])
    with pytest.raises(ValueError):
        specops.pixel_edges(np.array([1.0]))


def test_weights_are_gaussian_averaged_over_pixel():
    lo, hi, sigma = 1.0, 1.3, 0.2
    for x in (0.2, 0.9, 1.15, 1.6, 2.5):
        avg = integrate.quad(lambda c: np.exp(-(x - c) ** 2 / (2 * sigma ** 2)),
                             lo, hi)[0] / (sigma * np.sqrt(2 * np.pi))
        assert specops.pixel_lsf_weights(np.array([x]), lo, hi, sigma)[0] == \
            pytest.approx(avg, rel=1e-10, abs=1e-300)
    # far tails stay accurate (no cancellation) on both sides
    far = specops.pixel_lsf_weights(np.array([1.15 - 3.0, 1.15 + 3.0]), lo, hi, sigma)
    assert far[0] == pytest.approx(far[1], rel=1e-10) and far[0] > 0


def _model():
    wl = np.linspace(2.0, 3.0, 40001)
    flux = 1.0 - 0.6 * np.exp(-0.5 * ((wl - 2.5) / 0.0004) ** 2) \
        + 0.1 * np.sin(wl * 400)
    return wl, flux


def test_matches_brute_force_subpixel_average():
    wl, flux = _model()
    obs = np.linspace(2.45, 2.55, 120)           # pixel 0.00084; FWHM 1.5 px
    lo, hi = specops.pixel_edges(obs)
    R = obs / (1.5 * (hi - lo))
    pix = specops.conv_non_uniform_R(flux, wl, R, obs, edges=(lo, hi))
    # average of point-sampled Gaussian convolutions across each pixel
    k = 201
    frac = (np.arange(k) + 0.5) / k
    sub = lo[:, None] + frac[None, :] * (hi - lo)[:, None]
    sig = (obs / R / 2.355)[:, None] * np.ones((1, k))
    brute = np.empty(obs.size)
    for i in range(obs.size):
        vals = [specops._gaussian_average(flux, wl, c, s)[0]
                for c, s in zip(sub[i], sig[i])]
        brute[i] = np.mean(vals)
    np.testing.assert_allclose(pix, brute, rtol=0, atol=2e-5)
    point = specops.conv_non_uniform_R(flux, wl, R, obs)
    assert np.max(np.abs(pix - point)) > 1e-3   # it matters at 1.5 pixels


def test_narrow_pixels_reduce_to_gaussian():
    wl, flux = _model()
    obs = np.linspace(2.45, 2.55, 50)
    R = np.full(obs.size, 3000.0)
    narrow = (obs - 1e-9, obs + 1e-9)
    np.testing.assert_allclose(
        specops.conv_non_uniform_R(flux, wl, R, obs, edges=narrow),
        specops.conv_non_uniform_R(flux, wl, R, obs), rtol=1e-9)


def test_jax_matches_numpy():
    from forward_model.backends import jax_conv
    wl, flux = _model()
    obs = np.linspace(2.05, 2.95, 900)
    lo, hi = specops.pixel_edges(obs)
    R = obs / (1.7 * (hi - lo))
    a = specops.conv_non_uniform_R(flux, wl, R, obs, edges=(lo, hi))
    b = jax_conv.conv_non_uniform_R(flux, wl, R, obs, edges=(lo, hi))
    np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-13)
    # and the plain Gaussian cache is not reused for the pixelized one
    c = jax_conv.conv_non_uniform_R(flux, wl, R, obs)
    np.testing.assert_allclose(c, specops.conv_non_uniform_R(flux, wl, R, obs), rtol=1e-12)
    # edge windows reaching past the model grid fall back exactly as specops
    obs2 = np.linspace(1.999, 2.02, 40)
    lo2, hi2 = specops.pixel_edges(obs2)
    R2 = np.full(40, 300.0)
    np.testing.assert_allclose(
        jax_conv.conv_non_uniform_R(flux, wl, R2, obs2, edges=(lo2, hi2)),
        specops.conv_non_uniform_R(flux, wl, R2, obs2, edges=(lo2, hi2)), rtol=1e-12)


def _proc(monkeypatch, args, names=("x",), values=(0.0,)):
    monkeypatch.setattr(utils, "get_all_parametres", lambda d: (list(names), list(values)))
    wl, flux = _model()
    return specops.proc_spec(np.vstack((wl, flux)), list(values),
                             types.SimpleNamespace(dictionary={}), args,
                             do_scales=False, do_shift=False, do_conv=True)[1]


def test_proc_spec_rfile_and_fwhm(monkeypatch):
    obs = np.linspace(2.4, 2.6, 300)
    obspec = np.vstack((obs, np.ones(300), np.ones(300)))
    lo, hi = specops.pixel_edges(obs)
    R = np.full(300, 2700.0)
    rfile = types.SimpleNamespace(fwhm=None, obspec=obspec, R=R, logf_flag=np.ones(300),
                                  scales=np.zeros(300), conv_mode=None,
                                  backend="fortran", pixelized_lsf=True)
    wl, flux = _model()
    expected = specops.conv_non_uniform_R(flux, wl, 1.1 * R, obs, edges=(lo, hi))
    np.testing.assert_allclose(
        _proc(monkeypatch, rfile, ["resolution_scale"], [1.1]), expected, rtol=1e-13)

    fw = types.SimpleNamespace(fwhm=2.2, obspec=obspec, backend="fortran", pixelized_lsf=True)
    expected = specops.conv_non_uniform_R(flux, wl, obs / (2.0 * (hi - lo)), obs,
                                          edges=(lo, hi))
    np.testing.assert_allclose(
        _proc(monkeypatch, fw, ["resolution_scale"], [1.1]), expected, rtol=1e-13)

    # flag off: the existing paths, unchanged
    fw.pixelized_lsf = False
    np.testing.assert_array_equal(
        _proc(monkeypatch, fw),
        specops.prism_non_uniform(obspec, np.vstack((wl, flux)), 2.2))


def test_undersampling_warning(tmp_path):
    obs = np.linspace(3.0, 4.0, 1001)               # pixel 0.001 um
    obspec = np.vstack((obs, np.ones(1001), np.ones(1001)))
    f = tmp_path / "R.txt"
    np.savetxt(f, np.column_stack((np.full(1001, 2000.0), obs, np.ones(1001),
                                   np.zeros(1001))))   # FWHM 1.5-2 px
    with pytest.warns(UserWarning, match="undersampled"):
        utils.Instrument(R_file=str(f), obspec=obspec)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inst = utils.Instrument(R_file=str(f), obspec=obspec, pixelized_lsf=True)
        utils.Instrument(obspec=obspec, fwhm=2.2)       # well enough sampled
    assert inst.dictionary['params']['pixelized_lsf'] is True
    np.testing.assert_allclose(inst.fwhm_pixels(), obs / 2000.0 / 0.001)
