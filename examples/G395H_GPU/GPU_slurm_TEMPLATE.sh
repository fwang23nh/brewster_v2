#!/bin/bash
# Brewster v2 SLURM template: one retrieval on one GPU (JAX backend).
#
# Edit the lines marked EDIT, then submit from anywhere:
#
#   sbatch examples/G395H_GPU/GPU_slurm_TEMPLATE.sh
#
# The driver (one .py per object and set-up, e.g. from
# examples/G395H_GPU/G395H_GPU_TEMPLATE.py) sets everything about the run,
# including the run name and output directory; it takes no arguments.
#
# Layout: N MPI ranks on one GPU. Rank 0 coordinates emcee; ranks 1..N-1
# compute likelihoods and share the GPU, through MPS where it is installed,
# each with a fixed share of the GPU memory. 16 ranks = one physical core
# each on a UH GPU node (64 cores, 4 A100s): ~1,000 likelihoods/s at R30K.
# For R100k use fewer ranks (each holds its own copy of the line list on
# the GPU: ~12 GB at R100k, 3-18 um, 10 gases).
#
#SBATCH --job-name=MyObject_GPU          # EDIT
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2                # 2 hardware threads = 1 core per rank
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --mail-type=ALL
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.log
#SBATCH --partition=gpu

DRIVER=MyObject_G395H_R30K.py            # EDIT: driver file, in WDIR
WDIR=/home/bb/retrievals/v2_GPU_dev      # EDIT: Brewster working copy (after ./build)
LOGDIR=/beegfs/car/bb                    # EDIT: where the retrieval's log goes
CONDA_ENV=py311                          # EDIT
# compiled GPU kernels are kept here between runs: without it the first
# iteration takes ~10 min (every rank compiling every kernel)
export JAX_COMPILATION_CACHE_DIR=/beegfs/car/bb/jax_cache   # EDIT

echo "------------------------------------------------------"
echo "Job is running on nodes: $SLURM_JOB_NODELIST"
echo "SLURM: job ID is $SLURM_JOB_ID, job name is $SLURM_JOB_NAME"
echo "------------------------------------------------------"

# --- Conda environment ---
source ${HOME}/miniforge3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}

# --- Working directory ---
export PATH=${PATH}:${WDIR}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/usr/lib64/"
export PYTHONPATH=${WDIR}
cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

set -euo pipefail

LOG=${LOGDIR}/$(basename ${DRIVER} .py)_${SLURM_JOB_ID}.log
echo "driver ${DRIVER}, log ${LOG}, git $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import jax; print(jax.__version__, jax.devices())"

# several JAX processes on one GPU: don't let each grab 75% of its memory
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# optional MPS (does nothing where it isn't installed; BREWSTER_MPS=off to skip)
source scripts/gpu_mps.sh
start_gpu_mps
share_gpu_memory $(( SLURM_NTASKS - 1 ))    # rank 0 (emcee coordinator) doesn't use the GPU

start=$(date +%s)
mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH -x JAX_COMPILATION_CACHE_DIR \
    ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} \
    python ${DRIVER} > ${LOG} 2>&1
end=$(date +%s)
echo "Elapsed: $(( (end-start)/86400 ))d $(( (end-start)%86400/3600 ))h $(( (end-start)%3600/60 ))m"
