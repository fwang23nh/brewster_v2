#!/bin/bash
# SLURM job (UH cluster), one A100 under MPS: throughput of the real W0415
# R30K retrieval likelihood (test_module.lnprob: fixed-FWHM convolution,
# vrad, vsini, KCl slab; synthetic opacities), with a per-step breakdown.
# The W0415 GPU run reached only ~280 likelihoods/s with 8 workers, against
# ~650/s for the plain likelihood benchmark, and 3 -> 8 workers gained only
# 12%. Suspect: the rotational broadening (500 shifted interpolations per
# call). Compares the binary-search version (BREWSTER_JAX_ROTBROAD_FAST=0)
# with the new constant-offset version, at 1, 8 and 16 ranks.
# Needs W0415_G395H_spectrum.dat in the working directory.
#
#   sbatch benchmarks/gpu_w0415_lnprob_slurm.sh
#
# Two CPUs per task = one physical core per rank on nodes with 2 hardware
# threads per core (Open MPI binds each rank to a core; with 1 CPU per task
# 16 tasks got only 8 cores on gpu6, job 2741323).
#
#SBATCH --job-name=brew_w0415_lnprob
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=w0415_lnprob_%j.log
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
export BREWSTER_JAX_ROTBROAD_FAST=1

run () {   # $1 = label, $2 = ranks
    local label=$1 n=$2
    MPS_MPIRUN_ARGS=(${BASE_ARGS[@]+"${BASE_ARGS[@]}"})
    share_gpu_memory ${n}
    echo "===== ${label}, ${n} ranks (BREWSTER_JAX_ROTBROAD_FAST=${BREWSTER_JAX_ROTBROAD_FAST}) ====="
    mpirun -np ${n} ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x BREWSTER_JAX_ROTBROAD_FAST \
        python -m benchmarks.throughput_ranks --setup w0415 --seconds 45 \
        --json w0415_lnprob_${label}_ranks${n}_${J}.json \
        || echo "*** ${label}: ${n} ranks failed"
}

for N in 1 8 16; do
    BREWSTER_JAX_ROTBROAD_FAST=0 run oldrot ${N}
    BREWSTER_JAX_ROTBROAD_FAST=1 run newrot ${N}
done
