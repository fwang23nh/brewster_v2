#!/bin/bash
# Example SLURM job: JAX (GPU) vs Fortran forward model on one A100.
# Adjust partition/account/module lines for your cluster. Run from the
# repository root after ./build, with your Brewster Python env active and
# JAX installed with CUDA support, e.g.  pip install -U "jax[cuda12]"
#
#   sbatch benchmarks/profile_gpu_slurm_example.sh
#
#SBATCH --job-name=brew_gpu_bench
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=gpu_bench_%j.log
##SBATCH --partition=<gpu partition>

set -euo pipefail
nvidia-smi
python -c "import jax; print(jax.devices())"

# correctness of the JAX backend against Fortran (runs on the GPU)
python -m pytest -q tests/forward_model/test_jax_backend.py

# R10K, 1-15 um, 10 gases: both backends
python -m benchmarks.profile_backends --R 10000 --w1 1 --w2 15 --ngas 10 \
    --chunks 4096 8192 16384 32768 --json bench_r10k_${SLURM_JOB_ID}.json

# R100K, 3-18 um, 10 gases: JAX chunk sweep, Fortran once for comparison
python -m benchmarks.profile_backends --R 100000 --w1 3 --w2 18 --ngas 10 \
    --repeat 3 --chunks 8192 16384 32768 65536 --json bench_r100k_${SLURM_JOB_ID}.json
