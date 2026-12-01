#!/bin/bash
# SLURM job (UH cluster), one A100 under MPS: how far likelihood throughput
# scales with the number of ranks sharing the GPU.
#  - R10K (1-15 um): 1, 2, 4, 6, 8 ranks
#  - R30K (2.85-5.17 um, the W0415 size): 6, 8, 12, 16 ranks
#  - R100k (3-18 um): 3 ranks, each with a fixed 31% share of GPU memory
#    (12.4 GB line list per rank; 3 ranks ran out of memory when JAX grew
#    its memory on demand, job 2740957)
# Uses scripts/gpu_mps.sh (MPS where installed; BREWSTER_MPS=auto|on|off).
#
# Run from the repository root after ./build, with JAX installed with CUDA
# support in the env below (pip install -U "jax[cuda12]").
#
#   sbatch benchmarks/gpu_mps_scaling_slurm.sh
#
# Two CPUs per task = one physical core per rank on nodes with 2 hardware
# threads per core (Open MPI binds each rank to a core; with 1 CPU per task
# 16 tasks got only 8 cores on gpu6, job 2741323).
#
#SBATCH --job-name=brew_mps_scale
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=mps_scale_%j.log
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
echo "CPUs allocated: ${SLURM_CPUS_ON_NODE:-?}  ($(lscpu | grep -i "thread(s) per core" | tr -s " "))"
J=${SLURM_JOB_ID}

source scripts/gpu_mps.sh
start_gpu_mps

run () {   # $1 = label, $2 = ranks, rest = throughput_ranks arguments
    local label=$1 n=$2; shift 2
    mpirun -np ${n} -x XLA_PYTHON_CLIENT_PREALLOCATE -x XLA_PYTHON_CLIENT_MEM_FRACTION \
        ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} \
        python -m benchmarks.throughput_ranks "$@" --seconds 45 \
        --json mpsscale_${label}_ranks${n}_${J}.json \
        || echo "*** ${label}: ${n} ranks failed"
}

# JAX memory grows on demand (as in the retrievals)
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
for N in 1 2 4 6 8;   do run r10k  ${N} --R 10000 --w1 1 --w2 15; done
for N in 6 8 12 16;   do run r30k  ${N} --R 30000 --w1 2.85 --w2 5.17; done

# R100k: a fixed 31% memory pool per rank, reserved at start-up
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.31
run r100k_frac031 3 --R 100000 --w1 3 --w2 18

echo "--- MPS control log (last lines) ---"
tail -5 "${CUDA_MPS_LOG_DIRECTORY:-/nonexistent}/control.log" 2>/dev/null || true
