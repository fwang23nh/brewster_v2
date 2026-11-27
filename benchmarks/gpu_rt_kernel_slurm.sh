#!/bin/bash
# SLURM job (UH cluster), one A100: the single-kernel (Pallas) two-stream RT.
#  1. tests (incl. Pallas RT vs Fortran and vs the XLA RT, now on the GPU);
#  2. per-stage timings with the XLA RT and the Pallas RT (block sweep);
#  3. whole likelihood, R100k and R10k (the backend picks the Pallas RT on a
#     GPU if it compiles and agrees; the log says which RT was used);
#  4. throughput with 1 and 2 ranks on the GPU.
# Run from the repository root after ./build, with JAX installed with CUDA
# support in the env below (pip install -U "jax[cuda12]").
#
#   sbatch benchmarks/gpu_rt_kernel_slurm.sh
#
#SBATCH --job-name=brew_rtkernel
#SBATCH --ntasks=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=rtkernel_%j.log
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

# 1. tests on the GPU (the Pallas tests compile the real kernel here)
python -m pytest -q tests/forward_model/test_jax_backend.py || echo "*** SOME TESTS FAILED (benchmarks continue; see above) ***"

# 2. per-stage timings: XLA RT (unroll 1, 2) and Pallas RT (blocks 64/128/256)
python -m benchmarks.profile_jax_stages --R 100000 --w1 3 --w2 18 --ngas 10 \
    --unroll 1 2 --blocks 64 128 256 --json rtk_stages_r100k_${J}.json
python -m benchmarks.profile_jax_stages --R 100000 --w1 3 --w2 18 --ngas 10 \
    --chunk 0 --unroll 1 --blocks 128 --json rtk_stages_r100k_chunk0_${J}.json
python -m benchmarks.profile_jax_stages --R 10000 --w1 1 --w2 15 --ngas 10 \
    --unroll 1 16 --blocks 64 128 256 --json rtk_stages_r10k_${J}.json

# 3. whole likelihood with the default (auto) RT
python -m benchmarks.profile_likelihood --backend jax --R 100000 --w1 3 --w2 18 \
    --ncalls 20 --cprofile --json rtk_like_r100k_${J}.json
python -m benchmarks.profile_likelihood --backend jax --R 10000 --w1 1 --w2 15 \
    --ncalls 20 --json rtk_like_r10k_${J}.json

# 4. throughput, 1 and 2 ranks sharing the GPU (60 s each)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for N in 1 2; do
    mpirun -np ${N} python -m benchmarks.throughput_ranks --R 100000 --w1 3 --w2 18 \
        --seconds 60 --json rtk_ranks${N}_r100k_${J}.json
done
