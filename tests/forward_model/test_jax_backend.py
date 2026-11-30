"""JAX backend vs the Fortran forward model, stage by stage.

The JAX backend reproduces the Fortran arithmetic, including its single-
precision steps, so most stages agree to ~1e-12 or better. Line and CIA
opacities differ at the float32 rounding level (single-precision log10 /
power give results 1 ulp apart between libraries), which propagates to
~1e-6 in the spectrum.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from forward_model import backends                      # noqa: E402
from forward_model.backends import jax_prep             # noqa: E402
from forward_model.backends.jax_backend import JaxBackend  # noqa: E402
from tests.forward_model import cases                   # noqa: E402

# max relative differences allowed
TOL = dict(lines=5e-6, cia=1e-4, rayleigh=1e-12, hmbff=1e-12,
           cloud_ext=1e-12, cloud_scat=1e-12, cloud_gg=1e-12,
           flux=2e-5, cloud_phot_press=1e-10, other_phot_press=2e-5, cfunc=2e-5)


def maxrel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    m = (a != 0) | (b != 0)
    if not m.any():
        return 0.0
    return float(np.max(np.abs(a - b)[m] / np.abs(b)[m]))


@pytest.fixture(scope="module", params=cases.CASE_NAMES)
def case(request):
    inp = cases.build_case(request.param)
    ref = cases.run_fortran(inp, gnostics=1, diag=True)
    data, state = cases.to_backend_inputs(inp)
    return inp, ref, JaxBackend(data, chunk_size=1000), state


def test_layers_match(case):
    inp, ref, jb, state = case
    lay = jb.compute_intermediates(state)["layers"]
    for k in ("temp", "dz", "dp", "ndens", "mu", "fH2", "fHe", "fH", "fHmin"):
        np.testing.assert_allclose(getattr(lay, k), ref[f"layer_{k}"], rtol=1e-14, err_msg=k)
    np.testing.assert_allclose(lay.level_temp, ref["level_temp"], rtol=1e-14)


def test_opacities_match(case):
    inp, ref, jb, state = case
    im = jb.compute_intermediates(state)
    for k in ("lines", "cia", "rayleigh", "hmbff"):
        assert maxrel(im[k], ref[f"opd_{k}"][0]) < TOL[k], k
    for k in ("cloud_ext", "cloud_scat", "cloud_gg"):
        assert maxrel(im[k], ref[f"opd_{k}"]) < TOL[k], k


def test_spectrum_and_diagnostics_match(case):
    inp, ref, jb, state = case
    r = jb.compute_spectrum(state, gnostics=1)
    np.testing.assert_array_equal(r.wavelength, ref["wavelength"])
    assert maxrel(r.flux, ref["flux"]) < TOL["flux"]
    assert maxrel(r.cloud_phot_press, ref["cloud_phot_press"]) < TOL["cloud_phot_press"]
    assert maxrel(r.other_phot_press, ref["other_phot_press"]) < TOL["other_phot_press"]
    # contribution function: relative to its peak in each column (deep layers
    # underflow towards zero where relative differences are meaningless)
    peak = np.max(np.abs(ref["cfunc"]), axis=2, keepdims=True)
    assert np.max(np.abs(r.cfunc - ref["cfunc"]) / peak) < TOL["cfunc"]
    r0 = jb.compute_spectrum(state, gnostics=0)
    np.testing.assert_allclose(r0.flux, r.flux, rtol=1e-12)   # separately compiled
    assert r0.cfunc is None and r0.cloud_phot_press.shape == (1, 1)


def test_two_stream_exact_with_fortran_opacities():
    """The RT itself agrees to rounding when fed the Fortran opacities."""
    import jax.numpy as jnp
    from forward_model.backends import jax_kernels as K
    inp = cases.build_case("mie_hansen_grey")
    ref = cases.run_fortran(inp, diag=True)
    o = {k: ref[f"opd_{k}"][0] for k in cases.DIAG_OPD_NAMES}
    ext = (((o["cloud_ext"] + o["lines"]) + o["cia"]) + o["rayleigh"]) + o["hmbff"]
    scat = o["cloud_scat"] + o["rayleigh"]
    fup = K.two_stream_upflux(jnp.asarray(inp["wavenum"]), jnp.asarray(ref["level_temp"]),
                              jnp.asarray(ext), jnp.asarray(scat / ext),
                              jnp.asarray(o["cloud_gg"]))
    flux = np.asarray(fup) * np.float64(np.float32(inp["R2D2"]))
    assert maxrel(flux, ref["flux"]) < 1e-11


def _pallas_mode():
    # the real kernel on a GPU; the Pallas interpreter elsewhere
    return "pallas" if jax.default_backend() == "gpu" else "pallas_interpret"


def test_pallas_two_stream_with_fortran_opacities():
    """The single-kernel RT agrees with the Fortran to rounding as well."""
    import jax.numpy as jnp
    from forward_model.backends import jax_rt_pallas as P
    inp = cases.build_case("mie_hansen_grey")
    ref = cases.run_fortran(inp, diag=True)
    o = {k: ref[f"opd_{k}"][0] for k in cases.DIAG_OPD_NAMES}
    ext = (((o["cloud_ext"] + o["lines"]) + o["cia"]) + o["rayleigh"]) + o["hmbff"]
    scat = o["cloud_scat"] + o["rayleigh"]
    fup = P.two_stream_upflux(jnp.asarray(inp["wavenum"]), jnp.asarray(ref["level_temp"]),
                              jnp.asarray(ext), jnp.asarray(scat / ext),
                              jnp.asarray(o["cloud_gg"]),
                              interpret=(_pallas_mode() == "pallas_interpret"))
    flux = np.asarray(fup) * np.float64(np.float32(inp["R2D2"]))
    assert maxrel(flux, ref["flux"]) < 1e-11


@pytest.mark.parametrize("name", cases.CASE_NAMES)
def test_pallas_rt_matches_xla_rt(name):
    data, state = cases.to_backend_inputs(cases.build_case(name))
    a = JaxBackend(data, chunk_size=1000, rt="xla").compute_spectrum(state).flux
    b = JaxBackend(data, chunk_size=1000, rt=_pallas_mode()).compute_spectrum(state).flux
    assert maxrel(b, a) < 1e-11


def test_rt_choice():
    from forward_model.backends.jax_backend import choose_rt
    assert choose_rt(rt="xla") == "xla"
    with pytest.raises(ValueError):
        choose_rt(rt="cuda")
    if jax.default_backend() == "cpu":
        assert choose_rt() == "xla"          # auto: Pallas only on a GPU


@pytest.mark.parametrize("rt", ["xla", "pallas"])
def test_very_cold_layers_match_fortran(rt):
    """Upper layers down to 10 K (TPmod's floor), below the line-list grid."""
    inp = cases.build_case("mie_lognormal", R=3000., w1=2.85, w2=5.17)
    T = inp["temp"].copy()
    T[:20] = np.linspace(10., 70., 20)
    T[20:30] = np.maximum(T[20:30] * 0.25, 75.)
    inp["temp"] = T
    ref = cases.run_fortran(inp)
    data, state = cases.to_backend_inputs(inp)
    mode = _pallas_mode() if rt == "pallas" else "xla"
    flux = JaxBackend(data, chunk_size=4096, rt=mode).compute_spectrum(state).flux
    assert np.isfinite(flux).all()
    assert maxrel(flux, ref["flux"]) < TOL["flux"]


def test_chunking_does_not_change_results():
    inp = cases.build_case("patchy")
    data, state = cases.to_backend_inputs(inp)
    a = JaxBackend(data, chunk_size=257).compute_spectrum(state, gnostics=1)
    b = JaxBackend(data, chunk_size=4096).compute_spectrum(state, gnostics=1)
    np.testing.assert_array_equal(a.flux, b.flux)
    np.testing.assert_array_equal(a.cfunc, b.cfunc)


def test_scan_unroll_does_not_change_results(monkeypatch):
    from forward_model.backends import jax_kernels
    inp = cases.build_case("patchy")
    data, state = cases.to_backend_inputs(inp)
    a = JaxBackend(data, chunk_size=1024).compute_spectrum(state).flux
    monkeypatch.setattr(jax_kernels, "SCAN_UNROLL", 8)
    b = JaxBackend(data, chunk_size=1024).compute_spectrum(state).flux
    np.testing.assert_allclose(b, a, rtol=1e-13, atol=0)


def test_gas_names_follow_fortran():
    """CH4 is only recognised when the Fortran would recognise it."""
    import utils
    nul = np.array([b"h2o", b"ch4"], dtype="S15")          # NUL padded
    spc = utils.fortran_gasnames(["h2o", "ch4"])           # what Brewster now passes
    legacy = np.full((2, 10), b" ", dtype="c")             # old 2-D layout
    legacy[1, :3] = list("ch4")
    assert jax_prep.fortran_names(nul, 2)[1] != "ch4"
    assert jax_prep.fortran_names(spc, 2)[1] == "ch4"
    assert jax_prep.fortran_names(legacy, 2)[1] != "ch4"
    for names in (nul, spc, legacy):
        inp = cases.build_case("clear")
        g = [n.decode().strip() for n in inp["gasnames"]]
        if names is legacy:
            inp["gasnames"] = np.full((len(g), 10), b" ", dtype="c")
            for i, x in enumerate(g):
                inp["gasnames"][i, :len(x)] = list(x)
        elif names is spc:
            inp["gasnames"] = utils.fortran_gasnames(g)
        else:
            inp["gasnames"] = np.array([x.encode() for x in g], dtype="S15")
        ref = cases.run_fortran(inp, diag=True)
        data, state = cases.to_backend_inputs(inp)
        im = JaxBackend(data).compute_intermediates(state)
        assert maxrel(im["rayleigh"], ref["opd_rayleigh"][0]) < 1e-12
        assert maxrel(im["cia"], ref["opd_cia"][0]) < TOL["cia"]


def test_disort_not_supported():
    inp = cases.build_case("clear")
    data, state = cases.to_backend_inputs(inp)
    state.use_disort = 1
    with pytest.raises(NotImplementedError):
        backends.create_backend("jax", data).compute_spectrum(state)
