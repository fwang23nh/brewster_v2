#!/bin/bash
# SLURM job (UH cluster), one A100 under MPS: emcee/MPI dispatch overhead in
# the real W0415 R-file retrieval. In the full R-file run (job 2743390) the
# 15 workers were busy only ~45% of the time ([call stats]: 30 ms per
# likelihood, 53% of calls past the prior) at ~1.0 s per iteration, i.e.
# ~1.2 ms of waiting per walker: schwimmbad's MPIPool sends one walker per
# message and rank 0 handles every message itself.
# Three short R-file retrievals (600 iterations, real opacities, outputs
# W0415_pooltest_*) with 1, auto (~3) and 6 walkers per MPI task
# (retrieval_run.ChunkedPool, $BREWSTER_POOL_CHUNK). Compare the runtimes
# files and the [pool stats] / [call stats] lines in the logs.
#
#   sbatch benchmarks/gpu_w0415_pool_slurm.sh
#
#SBATCH --job-name=W0415_pooltest
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
#SBATCH --partition=gpu

echo "Job is running on nodes: $SLURM_JOB_NODELIST, job ID $SLURM_JOB_ID"

source /home/bb/miniforge3/etc/profile.d/conda.sh
conda activate py311

export WDIR=/home/bb/retrievals/v2_GPU_dev
export PATH=${PATH}:${WDIR}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/lib64/:/usr/lib64/:/beegfs/car/bb/MultiNest/lib/"
export PYTHONPATH=${WDIR}
cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`
set -uo pipefail

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/beegfs/car/bb/jax_cache
export W0415_CONFIG=rfile
export W0415_NITER=600
export BREWSTER_CALL_STATS=2000
export BREWSTER_POOL_STATS=200

source scripts/gpu_mps.sh
start_gpu_mps
share_gpu_memory $(( SLURM_NTASKS - 1 ))

for CHUNK in 1 0 6; do
    export BREWSTER_POOL_CHUNK=${CHUNK}
    export W0415_RUNNAME=W0415_pooltest_chunk${CHUNK}
    echo "===== walkers per task: ${CHUNK} (0 = auto) ====="
    t=$(date +%s)
    mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH \
        ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x W0415_RUNNAME -x W0415_CONFIG \
        -x JAX_COMPILATION_CACHE_DIR -x W0415_NITER -x BREWSTER_CALL_STATS \
        -x BREWSTER_POOL_STATS -x BREWSTER_POOL_CHUNK \
        python W0415_R30K_GPU.py > /beegfs/car/bb/${W0415_RUNNAME}.log 2>&1 \
        || echo "*** chunk ${CHUNK} failed"
    echo "(chunk ${CHUNK}: $(( $(date +%s) - t )) s)"
    grep -h "pool stats" /beegfs/car/bb/${W0415_RUNNAME}.log | tail -2
    grep -h "call stats" /beegfs/car/bb/${W0415_RUNNAME}.log | tail -3
    tail -4 runtimes_${W0415_RUNNAME}.dat 2>/dev/null
done
