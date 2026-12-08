#!/bin/bash
# SLURM job (UH cluster), one A100 under MPS: why the workers sat idle late in
# the W0415 R-file retrieval. Over the full run (job 2743390) they were busy
# only ~45% of the time (30 ms per likelihood, 53% of calls past the prior,
# ~1.0 s per iteration). The 600-iteration pool test from fresh starting
# walkers (job 2748664) showed them busy ~85%, with no gain from sending
# several walkers per MPI task, so the idling belongs to the late part of
# the run. These runs start from the final walkers of that R-file run
# (model.fresh = 1) with 1 and auto walkers per task, and the [call stats] /
# [pool stats] lines report, per stretch of calls: the likelihood time
# distribution (median, 99%, max), each worker's waiting time between calls,
# and rank 0's time per map and between maps.
#
#   sbatch benchmarks/gpu_w0415_pool_late_slurm.sh
#
#SBATCH --job-name=W0415_poollate
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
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

# final walker positions of the R-file run
START=W0415_rfile_final_walkers.pic
if [[ ! -f ${START} ]]; then
    if [[ -f W0415_G395H_R30K_Rfile_last_nc.pic ]]; then
        cp W0415_G395H_R30K_Rfile_last_nc.pic ${START}
    else
        python - <<'PY'
import pickle
s = pickle.load(open("/beegfs/car/bb/W0415_G395H_R30K_Rfile.pk1", "rb"))
pickle.dump(s.chain[:, -1, :], open("W0415_rfile_final_walkers.pic", "wb"))
PY
    fi
fi
python -c "import pickle; print('start walkers', pickle.load(open('${START}', 'rb')).shape)"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/beegfs/car/bb/jax_cache
export W0415_CONFIG=rfile
export W0415_NITER=600
export W0415_FRESH=1
export BREWSTER_CALL_STATS=1000
export BREWSTER_POOL_STATS=100

source scripts/gpu_mps.sh
start_gpu_mps
share_gpu_memory $(( SLURM_NTASKS - 1 ))

for CHUNK in 1 0; do
    export BREWSTER_POOL_CHUNK=${CHUNK}
    export W0415_RUNNAME=W0415_poollate_chunk${CHUNK}
    cp ${START} ${W0415_RUNNAME}_last_nc.pic       # read at start (fresh = 1)
    echo "===== late walkers, walkers per task: ${CHUNK} (0 = auto) ====="
    t=$(date +%s)
    mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH \
        ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x W0415_RUNNAME -x W0415_CONFIG \
        -x JAX_COMPILATION_CACHE_DIR -x W0415_NITER -x W0415_FRESH -x BREWSTER_CALL_STATS \
        -x BREWSTER_POOL_STATS -x BREWSTER_POOL_CHUNK \
        python W0415_R30K_GPU.py > /beegfs/car/bb/${W0415_RUNNAME}.log 2>&1 \
        || echo "*** chunk ${CHUNK} failed"
    echo "(chunk ${CHUNK}: $(( $(date +%s) - t )) s)"
    grep -h "pool stats" /beegfs/car/bb/${W0415_RUNNAME}.log | tail -3
    grep -h "call stats" /beegfs/car/bb/${W0415_RUNNAME}.log | tail -3
    tail -6 runtimes_${W0415_RUNNAME}.dat 2>/dev/null
done
