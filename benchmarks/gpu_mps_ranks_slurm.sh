#!/bin/bash
# SLURM job (UH cluster), one A100: likelihood throughput with several MPI
# ranks sharing the GPU, without and with NVIDIA MPS (Multi-Process
# Service), at the W0415 model size (R30K, 2.85-5.17 um) and at R100k.
#
# Without MPS, kernels from different processes take turns on the GPU
# (time slicing); with MPS they can run at the same time. The GPU nodes run
# CUDA 13.3, so this uses the legacy MPS control daemon
# (nvidia-cuda-mps-control), started for this job only and stopped at the end.
# MPS is optional: Brewster itself never uses or needs it. On a system
# without it this job runs the no-MPS half only.
#
# Run from the repository root after ./build, with JAX installed with CUDA
# support in the env below (pip install -U "jax[cuda12]").
#
#   sbatch benchmarks/gpu_mps_ranks_slurm.sh
#
#SBATCH --job-name=brew_mps
#SBATCH --ntasks=6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=mps_%j.log
#SBATCH --partition=gpu


echo "------------------------------------------------------"
echo "Job is running on nodes: $SLURM_JOB_NODELIST"
echo "------------------------------------------------------"
echo "SLURM: submitting host is $SLURM_SUBMIT_HOST"
echo "SLURM: working directory is $SLURM_SUBMIT_DIR"
echo "SLURM: job ID is $SLURM_JOB_ID"
echo "SLURM: job name is $SLURM_JOB_NAME"
echo "SLURM: partition is $SLURM_JOB_PARTITION"
echo "------------------------------------------------------"

# --- Conda environment ---
source /home/bb/miniforge3/etc/profile.d/conda.sh
conda activate py311

# --- Working directory ---
export WDIR=/home/bb/retrievals/v2_GPU_dev
export PATH=${PATH}:${WDIR}
# (bash syntax: append to LD_LIBRARY_PATH if it is already set)
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/lib64/:/usr/lib64/:/beegfs/car/bb/MultiNest/lib/"
export PYTHONPATH=${WDIR}

cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

set -uo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_mode --format=csv
python -c "import jax; print(jax.__version__, jax.devices())"
if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then HAVE_MPS=1; else HAVE_MPS=0; fi
echo "MPS available: ${HAVE_MPS}"
J=${SLURM_JOB_ID}
export XLA_PYTHON_CLIENT_PREALLOCATE=false

run_set () {   # $1 = label (nomps / mps)
    # W0415-sized model (R30K, 2.85-5.17 um): line list ~1 GB per rank
    for N in 1 2 3 4 6; do
        mpirun -np ${N} -x XLA_PYTHON_CLIENT_PREALLOCATE -x CUDA_MPS_PIPE_DIRECTORY \
            -x CUDA_MPS_LOG_DIRECTORY \
            python -m benchmarks.throughput_ranks --R 30000 --w1 2.85 --w2 5.17 \
            --seconds 45 --json mps_${1}_r30k_ranks${N}_${J}.json \
            || echo "*** ${1}: ${N} ranks at R30K failed"
    done
    # R100k 3-18 um: 12 GB line list per rank, so at most 2-3 ranks fit
    for N in 1 2 3; do
        mpirun -np ${N} -x XLA_PYTHON_CLIENT_PREALLOCATE -x CUDA_MPS_PIPE_DIRECTORY \
            -x CUDA_MPS_LOG_DIRECTORY \
            python -m benchmarks.throughput_ranks --R 100000 --w1 3 --w2 18 \
            --seconds 45 --json mps_${1}_r100k_ranks${N}_${J}.json \
            || echo "*** ${1}: ${N} ranks at R100k failed"
    done
}

# ---- 1. without MPS (time slicing) ----
export CUDA_MPS_PIPE_DIRECTORY=/nonexistent CUDA_MPS_LOG_DIRECTORY=/nonexistent
echo "===== without MPS ====="
run_set nomps

# ---- 2. with MPS: a control daemon private to this job ----
if [ "${HAVE_MPS}" != 1 ]; then
    echo "MPS not installed on this node: skipping the MPS runs"
    exit 0
fi
MPSDIR=${TMPDIR:-/tmp}/mps_${J}
export CUDA_MPS_PIPE_DIRECTORY=${MPSDIR}/pipe CUDA_MPS_LOG_DIRECTORY=${MPSDIR}/log
mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
stop_mps () { echo quit | nvidia-cuda-mps-control 2>/dev/null || true; }
trap stop_mps EXIT
nvidia-cuda-mps-control -d
sleep 2
echo "===== with MPS ====="
run_set mps
echo "MPS servers seen:"; echo get_server_list | nvidia-cuda-mps-control || true
echo "--- MPS control log ---"; tail -20 ${CUDA_MPS_LOG_DIRECTORY}/control.log || true
