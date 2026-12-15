#!/usr/bin/env python
"""Brewster v2 driver template: JWST/NIRSpec G395H retrieval on the GPU.

One driver file per object and retrieval set-up. Copy this file to the
repository root, rename it (e.g. W0415_G395H_R30K.py), edit the settings
below and launch it with examples/G395H_GPU/GPU_slurm_TEMPLATE.sh. The
driver takes no arguments: everything about the run is set in this file.

The set-up below is the one used for the W0415 R30K benchmark (late-T
dwarf): emcee, 9 uniform gases, T-P type 7, a Hansen slab of KCl, vrad and
vsini, and the NIRSpec R-file from Shajib et al. (2025).

  backend      "jax" runs the forward model, convolution and rotational
               broadening on the GPU; "fortran" is the CPU reference
  instrument   USE_R_FILE = True (default): resolving power from Shajib et
               al. 2025, one tolerance parameter per detector (NRS1, NRS2),
               post-pixelized LSF and a retrieved resolution_scale.
               Make the R-file once, before the run:
                   python scripts/make_nirspec_R_file.py <OBS_FILE> <R_FILE>
               USE_R_FILE = False: fixed FWHM (pixels), one tolerance
               parameter, as in the V1 runs
  MH prior     USE_MH_PRIOR = True adds the metallicity prior (MHprior);
               needs MH_GASES (formula for each gas name used for C, O, S)

Run from the repository root (after ./build):
    sbatch examples/G395H_GPU/GPU_slurm_TEMPLATE.sh   (edit its DRIVER first)
"""

import os

import numpy as np

import utils
import retrieval_run
import settings

# ================================================================ run
RUNNAME = "MyObject_G395H_R30K"          # output file names
OUTDIR = "/beegfs/car/bb/"               # output directory
BACKEND = "jax"                          # "jax" (GPU) or "fortran"
NITER = 30000                            # emcee iterations
FRESH = 0                                # 1: start from <RUNNAME>_last_nc.pic in OUTDIR

# ================================================================ data
OBS_FILE = "MyObject_G395H_spectrum.dat"     # wavelength (um), flux, error
WAVELENGTH_RANGE = [2.85, 5.17]              # model range: a little wider than the data
DIST, DIST_ERR = 10.0, 0.1                   # pc

USE_R_FILE = True
R_FILE = "MyObject_G395H_R_file.txt"         # scripts/make_nirspec_R_file.py
FWHM = 2.2                                   # pixels, only with USE_R_FILE = False

# ================================================================ opacities
XLIST = "data/gaslistR30K.dat"               # line-list index (sets model R)
XPATH = "/beegfs/car/bb/Linelists/"
CLOUDPATH = "../Clouds/"
DO_BFF = 0                                   # 1: H- bound-free and e-, H, H-, H2, He from the CE table

# ================================================================ gases
# names as in XLIST; all uniform ('U') here
GASLIST = ['h2o', 'iso_12C1H4', 'iso_12ch3D', 'iso_12co', 'iso_13co',
           'co2', 'nh3', 'h2s', 'ph3']
GASTYPES = ['U'] * len(GASLIST)

# starting distributions (the priors are Brewster's defaults, log VMR in [-12, 0])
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

USE_MH_PRIOR = False
# formula for each gas name that carries C, O or S (iso_ minor isotopologues left out)
MH_GASES = {'h2o': 'H2O', 'iso_12C1H4': 'CH4', 'iso_12co': 'CO', 'co2': 'CO2',
            'nh3': 'NH3', 'h2s': 'H2S', 'ph3': 'PH3'}

# ================================================================ T-P profile
# type 7: Tint, alpha, lndelta, T1, T2, T3
PTYPE = 7
ALLOW_INVERSION = True                       # type 7: allow T1-T3 to invert (as V1)
PT_INIT = {
    'Tint':    ['normal', 700.0, 20.0],
    'alpha':   ['uniform', 1.4, 1.6],
    'lndelta': ['normal', 0.0, 0.2],
    'T1':      ['normal', 150.0, 25.0],
    'T2':      ['normal', 200.0, 50.0],
    'T3':      ['normal', 300.0, 20.0],
}

# ================================================================ other parameters
REFINE_INIT = {
    'logg':  ['normal', 5.0, 0.2],
    'vrad':  ['normal', 0.0, 20.0],          # km/s
    'vsini': ['uniform', 0.0, 30.0],         # km/s
}

# ================================================================ clouds
# Mie slab: logp is log10 P (bar) of the cloud BASE, dp its thickness in dex
CLOUD = 'KCl_WS15'
CLOUD_INIT = {
    f'tau_mcs_{CLOUD}':      ['normal', 1.0, 0.1],
    f'logp_mcs_{CLOUD}':     ['normal', 0.3, 0.1],
    f'dp_mcs_{CLOUD}':       ['customized', utils.half_normal_distribution],   # |N(0,1)|
    f'hansen_a_mcs_{CLOUD}': ['normal', 0.0, 0.1],
    f'hansen_b_mcs_{CLOUD}': ['uniform', 0.0, 1.0],
}


# ================================================================ set-up
obspec = np.asfortranarray(np.loadtxt(OBS_FILE, dtype='d', unpack=True))

if USE_R_FILE:
    if not os.path.exists(R_FILE):
        raise FileNotFoundError(
            f"{R_FILE} not found: python scripts/make_nirspec_R_file.py {OBS_FILE} {R_FILE}")
    fwhm = None
    # Shajib et al. R describes the LSF before pixelization, and G395H is
    # undersampled (FWHM ~1.6-1.9 pixels), so average the LSF over each pixel
    instrument = utils.Instrument(wavelength_range=WAVELENGTH_RANGE, R_file=R_FILE,
                                  obspec=obspec, pixelized_lsf=True)
    extra = dict(retrieve_resolution=True)   # resolution_scale: N(1, 0.05) cut at 3 sigma
else:
    fwhm = FWHM
    instrument = utils.Instrument(wavelength_range=WAVELENGTH_RANGE, R_file=None,
                                  obspec=obspec, fwhm=fwhm)
    extra = {}
if USE_MH_PRIOR:
    extra.update(MHprior=True, MHprior_gases=MH_GASES)

re_params = utils.Retrieval_params(
    samplemode='mcmc', chemeq=0, gaslist=GASLIST, gastype_list=GASTYPES,
    do_fudge=1, ptype=PTYPE, do_clouds=1, npatches=1,
    cloud_name=[f'{CLOUD}.mieff'], cloud_type=['slab'], cloudpatch_index=[[1]],
    particle_dis=['hansen'], instrument=instrument,
    vrad=True, vsini=True, fwhm=fwhm, **extra)

model = utils.ModelConfig('mcmc', 1, cloudpath=CLOUDPATH, backend=BACKEND)
model.dist = DIST
model.dist_err = DIST_ERR
model.xlist = XLIST
model.xpath = XPATH
model.do_bff = DO_BFF
model.allow_inversion = ALLOW_INVERSION
model.niter = NITER
model.fresh = FRESH
model.update_dictionary()

io = utils.IOConfig()
io.outdir = OUTDIR
io.runname = RUNNAME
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

args_instance = utils.ArgsGen(re_params, model, instrument, obspec)
settings.init(args_instance)
retrieval_run.brewster_reterieval_run(re_params, model, io)
