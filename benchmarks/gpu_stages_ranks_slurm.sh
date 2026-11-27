#!/bin/bash
# SLURM job (UH cluster), one A100:
#  1. time each stage of the JAX forward model on the GPU, with a sweep of
#     the unroll factor for the RT's loops over layers;
#  2. likelihood throughput with 1, 2 and 3 MPI ranks sharing the GPU
#     (each rank with its own copy of the line list, ~12 GB at R100k).
# Run from the repository root after ./build, with JAX installed with CUDA
# support in the env below (pip install -U "jax[cuda12]").
#
#   sbatch benchmarks/gpu_stages_ranks_slurm.sh
#
#SBATCH --job-name=brew_stages
#SBATCH --ntasks=3
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --output=stages_%j.log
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

set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi -q | grep -i -A1 "compute mode" || true     # MPS needs "Exclusive_Process" or "Default"
python -c "import jax; print(jax.__version__, jax.devices())"
J=${SLURM_JOB_ID}

# 0. the JAX backend still matches the Fortran on the GPU
python -m pytest -q tests/forward_model/test_jax_backend.py

# 1. per-stage timings, R100k 3-18 um, default chunks (3 x 59725) and one chunk
python -m benchmarks.profile_jax_stages --R 100000 --w1 3 --w2 18 --ngas 10 \
    --unroll 1 2 4 8 16 --json stages_r100k_${J}.json
python -m benchmarks.profile_jax_stages --R 100000 --w1 3 --w2 18 --ngas 10 \
    --chunk 0 --unroll 1 8 --json stages_r100k_chunk0_${J}.json
#   (add --trace jax_trace_${J} to one of these for a kernel-level trace)

# 2. the same at R10k 1-15 um
python -m benchmarks.profile_jax_stages --R 10000 --w1 1 --w2 15 --ngas 10 \
    --unroll 1 4 16 --json stages_r10k_${J}.json

# 3. likelihood throughput with 1, 2, 3 ranks on the one GPU (60 s each)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for N in 1 2 3; do
    mpirun -np ${N} python -m benchmarks.throughput_ranks --R 100000 --w1 3 --w2 18 \
        --seconds 60 --json ranks${N}_r100k_${J}.json
done
