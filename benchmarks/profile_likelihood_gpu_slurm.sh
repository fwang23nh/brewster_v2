#!/bin/bash
# SLURM job (UH cluster): whole-likelihood profile on one A100, plus a check
# of the faster JAX backend set-up and larger chunk sizes.
# Run from the repository root after ./build, with JAX installed with CUDA
# support in the env below (pip install -U "jax[cuda12]").
#
#   sbatch benchmarks/profile_likelihood_gpu_slurm.sh
#
#SBATCH --job-name=brew_like_prof
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=like_prof_%j.log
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
python -c "import jax; print(jax.__version__, jax.devices())"
J=${SLURM_JOB_ID}

# 1. the updated JAX backend still matches the Fortran on the GPU
python -m pytest -q tests/forward_model/test_jax_backend.py

# 2. forward model only: new on-device set-up and larger chunks
#    (0 = the whole grid in one chunk). Fortran timing is already known.
python -m benchmarks.profile_backends --R 100000 --w1 3 --w2 18 --ngas 10 \
    --repeat 5 --skip-fortran --chunks 32768 65536 0 --json bench_r100k_v2_${J}.json

# 3. whole likelihood, R100k 3-18 um, JAX (with a cProfile of 3 calls)
python -m benchmarks.profile_likelihood --backend jax --R 100000 --w1 3 --w2 18 \
    --ncalls 20 --cprofile --json like_r100k_jax_${J}.json

# 4. the same with the Fortran backend, for comparison
python -m benchmarks.profile_likelihood --backend fortran --R 100000 --w1 3 --w2 18 \
    --ncalls 3 --json like_r100k_fortran_${J}.json

# 5. whole likelihood at R10k, 1-15 um, JAX
python -m benchmarks.profile_likelihood --backend jax --R 10000 --w1 1 --w2 15 \
    --ncalls 20 --json like_r10k_jax_${J}.json
