"""Mie clouds with extreme size distributions: no underflow/overflow.

The size-distribution sums are done in log space (shifted by the largest
term), so the normalisation stays finite where exp() of every term
under- or overflows (e.g. small Hansen b, or rg far off the radius grid).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from forward_model.backends import jax_prep              # noqa: E402
from forward_model.backends.jax_backend import JaxBackend  # noqa: E402
from tests.forward_model import cases                    # noqa: E402

# (case, cloud radius um, cloud sigma parameter)
EXTREMES = [
    ("mie_hansen_grey", 1.0, 0.01),     # b small: every term ~exp(-1000)
    ("mie_hansen_grey", 1e-5, 0.01),    # a*b tiny: exp(-r/ab) underflows
    ("mie_hansen_grey", 50.0, 1.0),     # b = 1: old lgamma((1-2b)/b) = lgamma(-1)
    ("mie_lognormal", 1e-6, 0.01),      # rg far below the radius grid
    ("mie_lognormal", 1e4, 0.01),       # rg far above it
]
NORMAL = [("mie_hansen_grey", 1.5, 0.15), ("mie_lognormal", 0.8, 0.4)]


def _case(name, rad, sig):
    inp = cases.build_case(name)
    cloudy = inp["cloudprof"][:, 0] > 0
    inp["cloudrad"][cloudy, 0] = rad
    inp["cloudsig"][cloudy, 0] = sig
    return inp


def _mie_grid(inp):
    return jax_prep.cloud_opacity_on_mie_grid(
        inp["cloudprof"], inp["cloudrad"], inp["cloudsig"], inp["cloudmap"],
        inp["cloud_opaname"], inp["cloudsize"], inp["clouddata"],
        inp["miewave"], inp["mierad"])


@pytest.mark.parametrize("name,rad,sig", EXTREMES + NORMAL)
def test_normalised_to_dtau_at_1um(name, rad, sig):
    inp = _case(name, rad, sig)
    if name == "mie_hansen_grey":       # leave out the power-law cloud
        inp["cloudprof"][:, 1] = 0.0
    # single terms may underflow to 0; nothing may divide by 0 or overflow
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        ext, scat, cqs, _ = _mie_grid(inp)
    assert np.all(np.isfinite(ext)) and np.all(np.isfinite(scat)) and np.all(np.isfinite(cqs))
    loc1 = int(np.argmin(np.abs(inp["miewave"] - jax_prep.E4_SINGLE)))
    layers = inp["cloudprof"][:, 0] > 1e-6
    # the distribution is normalised so the 1 um extinction is the layer's
    # dtau. Log-normal: as in the Fortran, the normalisation uses the radius
    # grid computed in single precision and the opacities the Mie file's
    # radii (5e-7 apart); far from rg that is amplified by ln(r/rg)/ln(rsig)^2.
    rtol = (2e-3 if (rad, sig) != (0.8, 0.4) else 1e-6) if name == "mie_lognormal" else 1e-10
    np.testing.assert_allclose(ext[0, layers, loc1], inp["cloudprof"][layers, 0], rtol=rtol)


@pytest.mark.parametrize("name,rad,sig", EXTREMES)
def test_fortran_and_jax_agree(name, rad, sig):
    inp = _case(name, rad, sig)
    ref = cases.run_fortran(inp, gnostics=0, diag=True)
    data, state = cases.to_backend_inputs(inp)
    im = JaxBackend(data, chunk_size=1000).compute_intermediates(state)
    for k in ("cloud_ext", "cloud_scat", "cloud_gg"):
        assert np.all(np.isfinite(ref[f"opd_{k}"])), k
        np.testing.assert_allclose(im[k], ref[f"opd_{k}"], rtol=1e-11, atol=1e-300, err_msg=k)
    assert np.all(np.isfinite(ref["flux"]))
