#!/bin/bash
# Example SLURM job: per-stage CPU timings of the Fortran forward model.
# Adjust partition/account/module lines for your cluster. Run from the
# repository root after ./build, with your Brewster Python env active.
#
#   sbatch benchmarks/profile_slurm_example.sh
#
#SBATCH --job-name=brew_profile
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=profile_%j.log
##SBATCH --partition=<cpu partition>

set -euo pipefail
export OMP_NUM_THREADS=1

python -m benchmarks.profile_forward --R 10000  --w1 1 --w2 15 --ngas 10 \
    --case mie_lognormal --repeat 5 --json profile_r10k_${SLURM_JOB_ID}.json

python -m benchmarks.profile_forward --R 100000 --w1 3 --w2 18 --ngas 10 \
    --case mie_lognormal --repeat 3 --json profile_r100k_${SLURM_JOB_ID}.json
