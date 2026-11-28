#!/bin/bash
# W0415 G395H retrieval at model R = 30,000 on one A100 (JAX backend, Pallas RT).
# 4 MPI ranks: rank 0 coordinates emcee, ranks 1-3 compute likelihoods and
# share the GPU (each with its own copy of the ~1 GB R30K line list).
# Run from the repository root after ./build:
#
#   sbatch W0415_R30K_GPU_slurm.sh
#
# The chain is snapshotted at iterations 10, 1000, 1500, ... (see
# retrieval_run). To restart from the last saved positions set
# model.fresh = 1 in W0415_R30K_GPU.py.
# Check the gpu partition's time limit (sinfo -p gpu) and adjust --time.
#
#SBATCH --job-name=W0415_R30K_GPU
#SBATCH --ntasks=4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=W0415_R30K_GPU_%j.log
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

# several JAX processes on one GPU: don't let each grab 75% of its memory
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# quick check: rotational broadening (vsini) on the GPU vs rotBroadInt
# (with the JAX backend on a GPU, proc_spec uses the JAX version; set
# BREWSTER_JAX_ROTBROAD=0 and add -x BREWSTER_JAX_ROTBROAD below to turn it off)
python - <<'PY'
import time, numpy as np
from rotBroadInt import rot_int_cmj as ref
from forward_model.backends.jax_rotbroad import rot_int_cmj
wl = np.exp(np.linspace(np.log(2.85), np.log(5.17), 17866))
fl = 1e-15 * (1 + 0.5 * np.sin(300 * wl))
rot_int_cmj(wl, fl, 20.0)
t = time.perf_counter(); [rot_int_cmj(wl, fl, 20.0 + i) for i in range(20)]; tj = (time.perf_counter() - t) / 20
t = time.perf_counter(); a = ref(wl, fl, 20.0); tn = time.perf_counter() - t
d = np.max(np.abs(rot_int_cmj(wl, fl, 20.0) / a - 1))
print(f"rotational broadening at R30K: JAX {1e3*tj:.1f} ms, rotBroadInt {1e3*tn:.1f} ms, max rel diff {d:.1e}")
PY

start=$(date +%s)
mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH \
    -x XLA_PYTHON_CLIENT_PREALLOCATE \
    python W0415_R30K_GPU.py > /beegfs/car/bb/W0415_G395H_R30K_GPU.log 2>&1
end=$(date +%s)
echo "Elapsed: $(( (end-start)/86400 ))d $(( (end-start)%86400/3600 ))h $(( (end-start)%3600/60 ))m"
