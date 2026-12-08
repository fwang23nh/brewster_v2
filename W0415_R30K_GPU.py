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

Configurations ($W0415_CONFIG, or setup(config=...)):
  fwhm      as above (default)
  rfile     R-file from Shajib et al. 2025 (W0415_G395H_R_file.txt, made by
            scripts/make_nirspec_R_file.py): two tolerance parameters
            (NRS1, NRS2), post-pixelized LSF, retrieved resolution_scale
  rfile_mh  rfile + the metallicity prior (MHprior, C/O/S as in V1)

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
R_FILE = "W0415_G395H_R_file.txt"       # scripts/make_nirspec_R_file.py
CONFIGS = ("fwhm", "rfile", "rfile_mh")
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

# Metallicity prior (rfile_mh): formulae for the gaslistR30K names; the
# iso_ names not listed (CH3D, 13CO) are left out.
MH_GASES = {'h2o': 'H2O', 'iso_12C1H4': 'CH4', 'iso_12co': 'CO', 'co2': 'CO2',
            'nh3': 'NH3', 'h2s': 'H2S', 'ph3': 'PH3'}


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
          outdir="/beegfs/car/bb/", runname=None, backend="jax", config=None):
    """Retrieval objects for this run: (re_params, model_config, io_config, obspec)."""
    config = config or os.environ.get("W0415_CONFIG", "fwhm")
    if config not in CONFIGS:
        raise ValueError(f"W0415_CONFIG must be one of {CONFIGS}, not {config!r}")
    obspec = np.asfortranarray(np.loadtxt(OBS_FILE, dtype='d', unpack=True))

    if config == "fwhm":
        fwhm, rfile_kw = 2.2, {}
        instrument = utils.Instrument(wavelength_range=WAVELENGTH_RANGE, R_file=None,
                                      obspec=obspec, fwhm=fwhm)
    else:
        if not os.path.exists(R_FILE):
            raise FileNotFoundError(
                f"{R_FILE} not found: python scripts/make_nirspec_R_file.py "
                f"{OBS_FILE} {R_FILE}")
        fwhm = None
        # Shajib et al. R is for the LSF before pixelization; the data are
        # undersampled (FWHM ~1.6-1.9 pixels), so average over the pixels.
        instrument = utils.Instrument(wavelength_range=WAVELENGTH_RANGE, R_file=R_FILE,
                                      obspec=obspec, pixelized_lsf=True)
        rfile_kw = dict(retrieve_resolution=True)
        if config == "rfile_mh":
            rfile_kw.update(MHprior=True, MHprior_gases=MH_GASES)
    re_params = utils.Retrieval_params(
        samplemode='mcmc', chemeq=0, gaslist=GASLIST, gastype_list=['U'] * len(GASLIST),
        do_fudge=1, ptype=7, do_clouds=1, npatches=1,
        cloud_name=[f'{CLOUD}.mieff'], cloud_type=['slab'], cloudpatch_index=[[1]],
        particle_dis=['hansen'], instrument=instrument,
        vrad=True, vsini=True, fwhm=fwhm, **rfile_kw)

    model = utils.ModelConfig('mcmc', 1, cloudpath=cloudpath, backend=backend)
    model.dist = 5.74
    model.dist_err = 0.1
    model.xlist = 'data/gaslistR30K.dat'
    model.xpath = xpath
    model.do_bff = 0
    model.allow_inversion = True      # T-P type 7: inversions allowed, as in V1
    model.niter = int(os.environ.get("W0415_NITER", "30000"))   # short test runs
    # $W0415_FRESH=1: start from the walker positions in <runname>_last_nc.pic
    model.fresh = int(os.environ.get("W0415_FRESH", "0"))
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
