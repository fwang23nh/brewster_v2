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
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=gpu_bench_%j.log
#SBATCH --partition=gpu


echo "------------------------------------------------------"
echo "Job is running on nodes: $SLURM_JOB_NODELIST"
echo "------------------------------------------------------"
echo "SLURM: submitting host is $SLURM_SUBMIT_HOST"
echo "SLURM: working directory is $SLURM_SUBMIT_DIR"
echo "SLURM: job ID is $SLURM_JOB_ID"
echo "SLURM: job name is $SLURM_JOB_NAME"
echo "SLURM: partition is $SLURM_JOB_PARTITION"
echo "SLURM: number of nodes is $SLURM_JOB_NUM_NODES"
echo "SLURM: tasks per node is $SLURM_NTASKS_PER_NODE"
echo "------------------------------------------------------"

# --- Conda environment ---
source /home/bb/miniforge3/etc/profile.d/conda.sh
conda activate py311


# --- Working directory ---
export WDIR=/home/bb/retrievals/v2_GPU_dev

# Add the working directory to your path
export PATH=${PATH}:${WDIR}
# Add WD to LD_LIBRARY_PATH
# (bash syntax: append to LD_LIBRARY_PATH if it is already set)
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/lib64/:/usr/lib64/:/beegfs/car/bb/MultiNest/lib/"

# Add WD to Python path
export PYTHONPATH=${WDIR}

cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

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
