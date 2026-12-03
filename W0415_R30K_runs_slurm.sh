#!/bin/bash
# W0415 G395H retrievals at model R = 30,000 on one A100 (JAX backend),
# 16 ranks (rank 0 coordinates emcee, ranks 1-15 share the GPU through MPS
# with fixed memory shares), in one of three configurations set by
# $W0415_CONFIG (see W0415_R30K_GPU.py):
#
#   fwhm      fixed FWHM = 2.2, one tolerance (as the GPU16 run; now with the
#             gc.freeze fix, fewer progress-file writes, log-space cloud sums
#             and the likelihood over every data point)
#   rfile     Shajib et al. (2025) R-file, two tolerances (NRS1/NRS2),
#             post-pixelized LSF, retrieved resolution_scale
#   rfile_mh  rfile + metallicity prior
#
# Submit from the repository root after ./build, e.g. all three:
#
#   for c in fwhm rfile rfile_mh; do
#       sbatch --job-name=W0415_$c --export=ALL,W0415_CONFIG=$c W0415_R30K_runs_slurm.sh
#   done
#
# Output names (override with W0415_RUNNAME in --export):
#   fwhm -> W0415_G395H_R30K_GPU16b, rfile -> W0415_G395H_R30K_Rfile,
#   rfile_mh -> W0415_G395H_R30K_Rfile_MH
# The R-file is made from the spectrum if it isn't there
# (scripts/make_nirspec_R_file.py).
#
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --mail-type=ALL
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.log
#SBATCH --partition=gpu


echo "------------------------------------------------------"
echo "Job is running on nodes: $SLURM_JOB_NODELIST"
echo "SLURM: job ID is $SLURM_JOB_ID, job name is $SLURM_JOB_NAME"
echo "------------------------------------------------------"

# --- Conda environment ---
source /home/bb/miniforge3/etc/profile.d/conda.sh
conda activate py311

# --- Working directory ---
export WDIR=/home/bb/retrievals/v2_GPU_dev
export PATH=${PATH}:${WDIR}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${WDIR}:/lib64:/usr/local/lib/:/lib64/:/usr/lib64/:/beegfs/car/bb/MultiNest/lib/"
export PYTHONPATH=${WDIR}

cd ${WDIR}
eval `/usr/bin/modulecmd bash load openmpi-5.0.5`

set -euo pipefail

export W0415_CONFIG=${W0415_CONFIG:-fwhm}
case "${W0415_CONFIG}" in
    fwhm)     default_name=W0415_G395H_R30K_GPU16b ;;
    rfile)    default_name=W0415_G395H_R30K_Rfile ;;
    rfile_mh) default_name=W0415_G395H_R30K_Rfile_MH ;;
    *) echo "unknown W0415_CONFIG=${W0415_CONFIG}"; exit 1 ;;
esac
export W0415_RUNNAME=${W0415_RUNNAME:-${default_name}}
echo "config ${W0415_CONFIG}, outputs ${W0415_RUNNAME}, git $(git rev-parse --short HEAD)"

if [[ "${W0415_CONFIG}" != fwhm && ! -f W0415_G395H_R_file.txt ]]; then
    python scripts/make_nirspec_R_file.py W0415_G395H_spectrum.dat W0415_G395H_R_file.txt
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import jax; print(jax.__version__, jax.devices())"

# several JAX processes on one GPU: don't let each grab 75% of its memory
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# optional MPS (does nothing where it isn't installed)
source scripts/gpu_mps.sh
start_gpu_mps
share_gpu_memory $(( SLURM_NTASKS - 1 ))    # rank 0 (emcee coordinator) doesn't use the GPU

start=$(date +%s)
mpirun -np ${SLURM_NTASKS} -x PATH -x PYTHONPATH -x LD_LIBRARY_PATH \
    ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x W0415_RUNNAME -x W0415_CONFIG \
    python W0415_R30K_GPU.py > /beegfs/car/bb/${W0415_RUNNAME}.log 2>&1
end=$(date +%s)
echo "Elapsed: $(( (end-start)/86400 ))d $(( (end-start)%86400/3600 ))h $(( (end-start)%3600/60 ))m"
