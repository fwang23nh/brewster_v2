#!/bin/bash
# McNuggets post-processing of one retrieval on CPU nodes (Fortran forward
# model): Lbol, Teff, R and M for 100000 posterior draws, written to
# <outdir>/<runname>_postprod.pk1. The run name and output directory are
# read from the retrieval's driver file (DRIVER below), which is not run.
#
# Edit the lines marked EDIT, then from anywhere:
#
#   sbatch examples/nuggets/mcnuggets_slurm_TEMPLATE.sh
#
# Cost: one model spectrum per draw over 0.7-20 um. At R30K (~100,000
# wavelengths) that is several seconds per draw per core, i.e. a few hundred
# core-hours for 100000 draws: use --test 640 first to time it.
# The line list for the whole range is held once per node in shared memory
# (R30K, 0.7-20 um: ~0.7 GB per gas for 64 layers and 27 temperatures).
#
#SBATCH --job-name=nuggets               # EDIT
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --mem=190000M
#SBATCH --mail-type=ALL
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
#SBATCH --partition=core32

DRIVER=MyObject_G395H_R30K.py            # EDIT: the retrieval's driver file, in WDIR
WDIR=/home/bb/retrievals/brewster_v2     # EDIT: Brewster working copy (after ./build)
LOGDIR=/beegfs/car/bb                    # EDIT
CONDA_ENV=py311                          # EDIT
NUG_ARGS=""                              # EDIT: e.g. "--test 640", "--w1 0.6 --w2 25", "--dist 11.56"

source ${HOME}/miniforge3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
export PATH=${PATH}:${WDIR}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64"
export PYTHONPATH=${WDIR}
cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

set -euo pipefail
LOG=${LOGDIR}/$(basename ${DRIVER} .py)_NUG_${SLURM_JOB_ID}.log
echo "nuggets for ${DRIVER} on ${SLURM_JOB_NODELIST}, log ${LOG}"

start=$(date +%s)
mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH \
    python mcnuggets.py ${DRIVER} --backend fortran ${NUG_ARGS} > ${LOG} 2>&1
end=$(date +%s)
echo "Elapsed: $(( (end-start)/86400 ))d $(( (end-start)%86400/3600 ))h $(( (end-start)%3600/60 ))m"
