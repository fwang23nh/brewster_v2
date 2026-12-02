#!/usr/bin/env python
"""W0415 NIRSpec G395H retrieval at model R = 30,000 on the GPU (JAX backend).

Benchmark against the finished Brewster V1 R30K run of the same data.

  data          W0415_G395H_spectrum.dat (2.88-5.14 um)
  line lists    data/gaslistR30K.dat, /beegfs/car/bb/Linelists/
  gases         h2o, CH4, CH3D, 12CO, 13CO, CO2, NH3, H2S, PH3; all uniform
                (isotopologues by their gaslistR30K names; iso_12C1H4 is
                passed to the forward model as CH4, so CH4 Rayleigh and
                H2-CH4 CIA are included)
  T-P profile   type 7, initialised around Tint = 700 K; inversions
                allowed and a 10 K floor (TPmod), as in V1
  clouds        Mie slab of KCl (KCl_WS15.mieff, Hansen sizes), base near 2 bar
  instrument    fixed FWHM = 2.2 (no R file), one tolerance parameter
  shifts        vrad and vsini retrieved (no dlambda)
  other         distance 5.74 +- 0.1 pc, do_bff = 0
  sampler       emcee, 16 walkers per parameter, 30000 iterations

Run with W0415_R30K_GPU_slurm.sh (one A100, 9 MPI ranks: rank 0
coordinates emcee, ranks 1-8 compute likelihoods on the GPU, through MPS
where it is installed).
With the JAX backend on a GPU the rotational broadening (vsini) also runs
on the GPU (forward_model/backends/jax_rotbroad.py).
"""

import os

import numpy as np

import utils
import retrieval_run
import settings

# ---------------------------------------------------------------- data
OBS_FILE = "W0415_G395H_spectrum.dat"
WAVELENGTH_RANGE = [2.85, 5.17]       # model range: data are 2.880-5.140 um

GASLIST = ['h2o', 'iso_12C1H4', 'iso_12ch3D', 'iso_12co', 'iso_13co',
           'co2', 'nh3', 'h2s', 'ph3']

# starting distributions (the priors themselves are Brewster's defaults:
# log VMR in [-12, 0], etc.)
GAS_INIT = {
    'h2o':        ['normal', -3.3, 0.3],
    'iso_12C1H4': ['normal', -3.3, 0.3],
    'iso_12ch3D': ['normal', -7.0, 0.5],
    'iso_12co':   ['normal', -5.5, 0.5],
    'iso_13co':   ['normal', -7.0, 0.5],
    'co2':        ['normal', -7.5, 0.5],
    'nh3':        ['normal', -5.0, 0.3],
    'h2s':        ['normal', -6.0, 0.5],
    'ph3':        ['normal', -8.0, 0.5],
}

# T-P profile type 7: Tint, alpha, lndelta, T1, T2, T3. Inversions are
# allowed (model.allow_inversion = True, as in V1). T1-T3 start as in the V1
# run (2M0415_P7KClSlab); delta ~ 1 and alpha ~ 1.5 put tau = 1 near 1 bar
# and the radiative-convective boundary near 2 bar, inside the prior.
PT_INIT = {
    'Tint':    ['normal', 700.0, 20.0],
    'alpha':   ['uniform', 1.4, 1.6],
    'lndelta': ['normal', 0.0, 0.2],
    'T1':      ['normal', 150.0, 25.0],     # as V1
    'T2':      ['normal', 200.0, 50.0],     # as V1
    'T3':      ['normal', 300.0, 20.0],     # as V1
}

REFINE_INIT = {
    'logg':  ['normal', 5.0, 0.2],
    'vrad':  ['normal', 0.0, 20.0],     # km/s
    'vsini': ['uniform', 0.0, 30.0],    # km/s
}

CLOUD = 'KCl_WS15'


# Slab: logp is the log10 pressure (bar) of the cloud BASE and dp the
# thickness in dex (top = base - dp), in V2 (cloud_dic_new.atlas, Priors)
# as in this V1 run. Starting values as in V1.
CLOUD_INIT = {
    f'tau_mcs_{CLOUD}':      ['normal', 1.0, 0.1],
    f'logp_mcs_{CLOUD}':     ['normal', 0.3, 0.1],
    f'dp_mcs_{CLOUD}':       ['customized', utils.half_normal_distribution],   # |N(0,1)|
    f'hansen_a_mcs_{CLOUD}': ['normal', 0.0, 0.1],
    f'hansen_b_mcs_{CLOUD}': ['uniform', 0.0, 1.0],
}


def setup(xpath="/beegfs/car/bb/Linelists/", cloudpath="../Clouds/",
          outdir="/beegfs/car/bb/", runname=None, backend="jax"):
    """Retrieval objects for this run: (re_params, model_config, io_config, obspec)."""
    obspec = np.asfortranarray(np.loadtxt(OBS_FILE, dtype='d', unpack=True))

    instrument = utils.Instrument(wavelength_range=WAVELENGTH_RANGE, R_file=None,
                                  obspec=obspec, fwhm=2.2)
    re_params = utils.Retrieval_params(
        samplemode='mcmc', chemeq=0, gaslist=GASLIST, gastype_list=['U'] * len(GASLIST),
        do_fudge=1, ptype=7, do_clouds=1, npatches=1,
        cloud_name=[f'{CLOUD}.mieff'], cloud_type=['slab'], cloudpatch_index=[[1]],
        particle_dis=['hansen'], instrument=instrument,
        vrad=True, vsini=True, fwhm=2.2)

    model = utils.ModelConfig('mcmc', 1, cloudpath=cloudpath, backend=backend)
    model.dist = 5.74
    model.dist_err = 0.1
    model.xlist = 'data/gaslistR30K.dat'
    model.xpath = xpath
    model.do_bff = 0
    model.allow_inversion = True      # T-P type 7: inversions allowed, as in V1
    model.niter = 30000
    model.update_dictionary()

    io = utils.IOConfig()
    io.outdir = outdir
    # $W0415_RUNNAME lets a job script name its outputs without editing this file
    io.runname = runname or os.environ.get("W0415_RUNNAME", "W0415_G395H_R30K_GPU")
    io.update_dictionary()

    d = re_params.dictionary
    for gas, dist in GAS_INIT.items():
        d['gas'][gas]['params']['log_abund']['MC_init_dis'] = dist
    for p, dist in PT_INIT.items():
        d['pt']['params'][p]['MC_init_dis'] = dist
    for p, dist in REFINE_INIT.items():
        d['refinement_params']['params'][p]['MC_init_dis'] = dist
    cloud = d['cloud']['patch 1'][f'Mie scattering cloud slab--{CLOUD}.mieff']['params']
    for p, dist in CLOUD_INIT.items():
        cloud[p]['MC_init_dis'] = dist

    return re_params, model, io, instrument, obspec


if __name__ == "__main__":
    re_params, model, io, instrument, obspec = setup()
    args_instance = utils.ArgsGen(re_params, model, instrument, obspec)
    settings.init(args_instance)
    retrieval_run.brewster_reterieval_run(re_params, model, io)
