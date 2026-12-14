"""do_bff = 1 with a 5-row bff: e-, H, H-, H2 and He from the chemical
equilibrium table, scaled together to fill what the trace gases leave."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from forward_model.backends.jax_backend import JaxBackend  # noqa: E402
from tests.forward_model import cases                    # noqa: E402

FRACTIONS = ("fe", "fH", "fHmin", "fH2", "fHe")


def _case(h2=-0.08, he=-0.80, trace_shift=0.0):
    inp = cases.build_case("clear_bff")
    nl = inp["press"].size
    lp = np.log10(inp["press"].astype(float))
    h2_he = np.vstack([np.full(nl, h2) + 0.01 * lp, np.full(nl, he) - 0.01 * lp])
    inp["bff"] = np.asfortranarray(np.vstack([inp["bff"], h2_he]), dtype="float64")
    inp["logVMR"] = np.asfortranarray(inp["logVMR"] + trace_shift)
    return inp


def _layers(inp):
    ref = cases.run_fortran(inp, gnostics=0, diag=True)
    data, state = cases.to_backend_inputs(inp)
    jb = JaxBackend(data, chunk_size=1000)
    return ref, jb.compute_intermediates(state)["layers"], jb, state


def test_fractions_scaled_to_fill_what_trace_gases_leave():
    inp = _case()
    ref, lay, jb, state = _layers(inp)
    trace = np.sum(10.0 ** inp["logVMR"], axis=0)
    table = 10.0 ** inp["bff"]                      # e-, H, H-, H2, He
    scale = (1.0 - trace) / table.sum(axis=0)
    for k, name in enumerate(FRACTIONS):
        np.testing.assert_allclose(getattr(lay, name), scale * table[k], rtol=1e-13)
        if name != "fe":                             # not in marv_diag's layer output
            np.testing.assert_allclose(ref[f"layer_{name}"], scale * table[k], rtol=1e-12,
                                       err_msg=name)
    total = trace + sum(getattr(lay, n) for n in FRACTIONS)
    np.testing.assert_allclose(total, 1.0, rtol=1e-14)
    assert np.all(lay.mu > 0)
    np.testing.assert_allclose(lay.mu, ref["layer_mu"], rtol=1e-12)


def test_jax_matches_fortran_spectrum():
    inp = _case()
    ref = cases.run_fortran(inp, gnostics=0)
    data, state = cases.to_backend_inputs(inp)
    r = JaxBackend(data, chunk_size=1000).compute_spectrum(state, gnostics=0)
    np.testing.assert_allclose(r.flux, ref["flux"], rtol=2e-5)
    # and it differs from the old 0.84:0.16 split (3-row bff)
    old = cases.run_fortran(cases.build_case("clear_bff"), gnostics=0)
    assert not np.allclose(old["flux"], ref["flux"], rtol=1e-6, atol=0)


def test_trace_gases_filling_a_layer_give_zero_bulk():
    inp = _case(trace_shift=3.5)                    # trace VMRs sum > 1
    ref, lay, _, _ = _layers(inp)
    assert np.any(np.sum(10.0 ** inp["logVMR"], axis=0) >= 1)
    full = np.sum(10.0 ** inp["logVMR"], axis=0) >= 1
    for name in FRACTIONS:
        assert np.all(getattr(lay, name)[full] == 0)
        if name != "fe":
            assert np.all(ref[f"layer_{name}"][full] == 0)
    assert np.all(lay.mu > 0) and np.all(ref["layer_mu"] > 0)


def test_three_row_bff_unchanged():
    inp = cases.build_case("clear_bff")
    assert inp["bff"].shape[0] == 3
    ref, lay, _, _ = _layers(inp)
    fboth = (1.0 - (np.sum(10.0 ** inp["logVMR"], axis=0)
                    + (10.0 ** inp["bff"]).sum(axis=0))).astype(np.float32)
    np.testing.assert_allclose(ref["layer_fH2"], np.float32(0.84) * fboth, rtol=1e-6)
    np.testing.assert_allclose(lay.fH2, ref["layer_fH2"], rtol=1e-14)


def test_table_columns():
    import utils
    import pickle
    met, co, T, P, names, ab = pickle.load(open(utils._DATA_DIR / "chem_eq_tables_P3K.pic", "rb"))
    idx = utils.bff_species_indices(names)
    assert [names[i] for i in idx] == ["e-", "H", "H-", "H2", "He"]
    press = np.logspace(-4, 2.3, 20)
    bff_raw = utils.sort_bff_and_CE(0, utils._DATA_DIR / "chem_eq_tables_P3K.pic", press, ["h2o"])[0]
    assert bff_raw.shape == (T.size, press.size, 5)
    # at solar metallicity H2 + He dominate where the gas is molecular
    cold = np.argmin(np.abs(T - 1000))
    assert np.all(10 ** bff_raw[cold, :, 3] > 0.7) and np.all(10 ** bff_raw[cold, :, 4] > 0.1)
