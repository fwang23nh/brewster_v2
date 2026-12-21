#!/bin/bash
# McNuggets post-processing of one retrieval on one GPU (JAX forward model):
# Lbol, Teff, R and M for 100000 posterior draws, written to
# <outdir>/<runname>_postprod.pk1. The run name and output directory are
# read from the retrieval's driver file (DRIVER below), which is not run.
#
# Edit the lines marked EDIT, then from anywhere:
#
#   sbatch examples/nuggets/mcnuggets_gpu_slurm_TEMPLATE.sh
#
# All ranks compute spectra on the GPU (no emcee coordinator here), each
# with its own copy of the 0.7-20 um line list on the GPU: R30K, 12 gases is
# ~8 GB per rank, so 4 ranks on an 80 GB A100 (fewer for more gases or a
# wider range). For the CPU version see mcnuggets_slurm_TEMPLATE.sh.
#
#SBATCH --job-name=nuggets_gpu           # EDIT
#SBATCH --ntasks=4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --mail-type=ALL
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log
#SBATCH --partition=gpu

DRIVER=MyObject_G395H_R30K.py            # EDIT: the retrieval's driver file, in WDIR
WDIR=/home/bb/retrievals/v2_GPU_dev      # EDIT: Brewster working copy (after ./build)
LOGDIR=/beegfs/car/bb                    # EDIT
CONDA_ENV=py311                          # EDIT
NUG_ARGS=""                              # EDIT: e.g. "--test 400", "--w1 0.6 --w2 25", "--dist 11.56"
export JAX_COMPILATION_CACHE_DIR=/beegfs/car/bb/jax_cache   # EDIT

source ${HOME}/miniforge3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
export PATH=${PATH}:${WDIR}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/usr/lib64/"
export PYTHONPATH=${WDIR}
cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

set -euo pipefail
LOG=${LOGDIR}/$(basename ${DRIVER} .py)_NUG_${SLURM_JOB_ID}.log
echo "nuggets for ${DRIVER} on ${SLURM_JOB_NODELIST}, log ${LOG}"
nvidia-smi --query-gpu=name,memory.total --format=csv

export XLA_PYTHON_CLIENT_PREALLOCATE=false
source scripts/gpu_mps.sh
start_gpu_mps
share_gpu_memory ${SLURM_NTASKS}         # every rank uses the GPU

start=$(date +%s)
mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH -x JAX_COMPILATION_CACHE_DIR \
    ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} \
    python mcnuggets.py ${DRIVER} --backend jax ${NUG_ARGS} > ${LOG} 2>&1
end=$(date +%s)
echo "Elapsed: $(( (end-start)/86400 ))d $(( (end-start)%86400/3600 ))h $(( (end-start)%3600/60 ))m"
