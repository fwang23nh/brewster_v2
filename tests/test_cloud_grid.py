"""ArgsGen reads only the Mie files of the clouds in the run."""

import numpy as np
import pytest

import utils
from tests.forward_model import cases


def _make_args(monkeypatch, cloud_names, grids=None, gaslist=('h2o',), **rp_kwargs):
    requested = []
    data, miewave, mierad = cases.synthetic_mie(len(cloud_names), nrad=20)

    def get_clouddata(name, cloudpath=None):
        requested.append(name)
        k = [c.replace('.mieff', '') for c in cloud_names].index(name.replace('.mieff', ''))
        mw = miewave if grids is None else grids[k]
        return [data[k, 0], data[k, 1], data[k, 2]], mw, mierad

    wavenum = cases.wavenumber_grid(2.9, 5.1, 3000.0)

    def get_gasdetails(gaslist, w1, w2, xpath=None, xlist=None):
        return (cases.line_temps(), wavenum.copy(), utils.fortran_gasnames(gaslist),
                np.asfortranarray(np.full(len(gaslist), 18.0), dtype='float32'), wavenum.size)

    monkeypatch.setattr(utils, "get_clouddata", get_clouddata)
    monkeypatch.setattr(utils, "get_gasdetails", get_gasdetails)
    wl = np.linspace(2.95, 5.05, 300)
    obspec = np.asfortranarray(np.vstack([wl, np.full(wl.size, 1e-15), np.full(wl.size, 1e-17)]))
    inst = utils.Instrument(wavelength_range=[2.9, 5.1], obspec=obspec, fwhm=2.2)
    n = len(cloud_names)
    rp = utils.Retrieval_params(
        samplemode='mcmc', chemeq=0, gaslist=list(gaslist), gastype_list=['U'] * len(gaslist), do_fudge=1,
        ptype=7, do_clouds=1, npatches=1, cloud_name=cloud_names,
        cloud_type=['slab', 'deck'][:n], cloudpatch_index=[[1]] * n,
        particle_dis=['hansen'] * n, instrument=inst, vrad=False, vsini=False, fwhm=2.2,
        **rp_kwargs)
    model = utils.ModelConfig('mcmc', 1, cloudpath="synthetic/")
    model.dist, model.xlist, model.xpath, model.do_bff = 5.0, "x", "x/", 0
    model.update_dictionary()
    return utils.ArgsGen(rp, model, inst, obspec), requested, data


def test_only_the_runs_mie_files_are_read(monkeypatch):
    args, requested, data = _make_args(monkeypatch, ['KCl_WS15.mieff'])
    assert requested == ['KCl_WS15.mieff']                 # no H2O.mieff
    np.testing.assert_array_equal(args.cloudata[0], data[0])


def test_two_clouds_each_read_once(monkeypatch):
    args, requested, data = _make_args(monkeypatch, ['KCl_WS15.mieff', 'Na2S.mieff'])
    assert sorted(requested) == ['KCl_WS15.mieff', 'Na2S.mieff']
    for k in range(2):
        np.testing.assert_array_equal(args.cloudata[k], data[k])


def test_mismatched_mie_grids_are_an_error(monkeypatch):
    _, miewave, _ = cases.synthetic_mie(1, nrad=20)
    with pytest.raises(ValueError, match="grid"):
        _make_args(monkeypatch, ['KCl_WS15.mieff', 'Na2S.mieff'], grids=[miewave, miewave * 1.01])
