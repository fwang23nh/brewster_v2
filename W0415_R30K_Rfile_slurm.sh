#!/bin/bash
# W0415 G395H retrieval at model R = 30,000 on one A100 (JAX backend),
# 16 ranks: rank 0 coordinates emcee, ranks 1-15 share the GPU through MPS
# with fixed memory shares. Configuration 'rfile' of W0415_R30K_GPU.py:
# Shajib et al. (2025) R-file (W0415_G395H_R_file.txt), two tolerances
# (NRS1/NRS2), post-pixelized LSF, retrieved resolution_scale.
# Outputs: W0415_G395H_R30K_Rfile
#
# Submit from the repository root after ./build:
#
#   sbatch W0415_R30K_Rfile_slurm.sh
#
#SBATCH --job-name=W0415_rfile
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --mail-type=ALL
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.log
#SBATCH --partition=gpu


echo "------------------------------------------------------"
echo "Job is running on nodes: $SLURM_JOB_NODELIST"
echo "SLURM: job ID is $SLURM_JOB_ID, job name is $SLURM_JOB_NAME"
echo "------------------------------------------------------"

# --- Conda environment ---
source /home/bb/miniforge3/etc/profile.d/conda.sh
conda activate py311

# --- Working directory ---
export WDIR=/home/bb/retrievals/v2_GPU_dev
export PATH=${PATH}:${WDIR}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/lib64/:/usr/lib64/:/beegfs/car/bb/MultiNest/lib/"
export PYTHONPATH=${WDIR}

cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

set -euo pipefail

export W0415_CONFIG=rfile
export W0415_RUNNAME=W0415_G395H_R30K_Rfile
echo "config ${W0415_CONFIG}, outputs ${W0415_RUNNAME}, git $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

if [[ ! -f W0415_G395H_R_file.txt ]]; then
    python scripts/make_nirspec_R_file.py W0415_G395H_spectrum.dat W0415_G395H_R_file.txt
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import jax; print(jax.__version__, jax.devices())"

# several JAX processes on one GPU: don't let each grab 75% of its memory
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# keep compiled GPU kernels between runs: the first iteration took ~10 min
# (each of the 15 ranks compiling every kernel; one took 2 min)
export JAX_COMPILATION_CACHE_DIR=/beegfs/car/bb/jax_cache

# optional MPS (does nothing where it isn't installed)
source scripts/gpu_mps.sh
start_gpu_mps
share_gpu_memory $(( SLURM_NTASKS - 1 ))    # rank 0 (emcee coordinator) doesn't use the GPU

start=$(date +%s)
mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH \
    ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x W0415_RUNNAME -x W0415_CONFIG -x JAX_COMPILATION_CACHE_DIR \
    python W0415_R30K_GPU.py > /beegfs/car/bb/${W0415_RUNNAME}.log 2>&1
end=$(date +%s)
echo "Elapsed: $(( (end-start)/86400 ))d $(( (end-start)%86400/3600 ))h $(( (end-start)%3600/60 ))m"
