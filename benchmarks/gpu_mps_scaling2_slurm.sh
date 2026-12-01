#!/bin/bash
# SLURM job (UH cluster), one A100 under MPS: throughput with 8-16 ranks,
# each with a fixed share of GPU memory (scripts/gpu_mps.sh share_gpu_memory).
# 12 and 16 ranks ran out of memory at set-up when JAX grew its memory on
# demand (job 2741012).
#  - R30K (2.85-5.17 um, W0415 size): 8 (to compare with on-demand), 12, 16 ranks
#  - R10K (1-15 um): 12, 16 ranks
# If a 16-rank run fails it is retried once with XLA autotuning off
# (autotuning needs extra scratch memory at set-up).
#
# Run from the repository root after ./build, with JAX installed with CUDA
# support in the env below (pip install -U "jax[cuda12]").
#
#   sbatch benchmarks/gpu_mps_scaling2_slurm.sh
#
# Two CPUs per task = one physical core per rank on nodes with 2 hardware
# threads per core (Open MPI binds each rank to a core; with 1 CPU per task
# 16 tasks got only 8 cores on gpu6, job 2741323).
#
#SBATCH --job-name=brew_mps_scale2
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=mps_scale2_%j.log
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
BASE_ARGS=(${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"})

run () {   # $1 = label, $2 = ranks, rest = throughput_ranks arguments; returns status
    local label=$1 n=$2; shift 2
    MPS_MPIRUN_ARGS=(${BASE_ARGS[@]+"${BASE_ARGS[@]}"})
    share_gpu_memory ${n}
    mpirun -np ${n} ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x XLA_FLAGS \
        python -m benchmarks.throughput_ranks "$@" --seconds 45 \
        --json mpsscale2_${label}_ranks${n}_${J}.json
    local status=$?
    [ ${status} -eq 0 ] || echo "*** ${label}: ${n} ranks failed"
    return ${status}
}

export XLA_FLAGS="${XLA_FLAGS:-}"
R30K=(--R 30000 --w1 2.85 --w2 5.17)
R10K=(--R 10000 --w1 1 --w2 15)

run r30k 8  "${R30K[@]}"
run r30k 12 "${R30K[@]}"
run r30k 16 "${R30K[@]}" || XLA_FLAGS="--xla_gpu_autotune_level=0" run r30k_noautotune 16 "${R30K[@]}"
run r10k 12 "${R10K[@]}"
run r10k 16 "${R10K[@]}" || XLA_FLAGS="--xla_gpu_autotune_level=0" run r10k_noautotune 16 "${R10K[@]}"

echo "--- MPS control log (last lines) ---"
tail -5 "${CUDA_MPS_LOG_DIRECTORY:-/nonexistent}/control.log" 2>/dev/null || true
