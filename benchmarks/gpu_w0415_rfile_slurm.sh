#!/bin/bash
# SLURM job (UH cluster), one A100 under MPS: why the W0415 R-file runs are
# ~3x slower per iteration than the fixed-FWHM run (1.5-2.5 s vs 0.5 s,
# Dec 2026). Times the real lnprob (synthetic opacities) at 16 ranks for
# posterior walkers of each run, with a per-step breakdown, and switches off
# the R-file extras one at a time:
#   fwhm                     fixed FWHM (Fortran prism convolution)
#   rfile                    R-file, pixelized LSF, retrieved resolution_scale
#   rfile_scale1             resolution_scale = 1 (convolution set-up cached)
#   rfile_nopix              no pixelization
#   rfile_scale1_nopix       both
# Needs W0415_G395H_spectrum.dat, W0415_G395H_R_file.txt and the walker
# files W0415_thetas_fwhm.npy / W0415_thetas_rfile.npy (last iteration of
# W0415_G395H_R30K_GPU16b and of the R-file snapshot) in the working directory.
#
#   sbatch benchmarks/gpu_w0415_rfile_slurm.sh
#
#SBATCH --job-name=W0415_rfile_bench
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
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
J=${SLURM_JOB_ID}

# compiled kernels are kept between the runs below (and for later jobs)
export JAX_COMPILATION_CACHE_DIR=/beegfs/car/bb/jax_cache

source scripts/gpu_mps.sh
start_gpu_mps
BASE_ARGS=(${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"})

run () {   # $1 = label, $2 = ranks, rest = throughput_ranks options
    local label=$1 n=$2; shift 2
    MPS_MPIRUN_ARGS=(${BASE_ARGS[@]+"${BASE_ARGS[@]}"})
    share_gpu_memory ${n}
    echo "===== ${label}, ${n} ranks: $* ====="
    local t=$(date +%s)
    mpirun -np ${n} ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} -x JAX_COMPILATION_CACHE_DIR \
        python -m benchmarks.throughput_ranks --setup w0415 --seconds 60 "$@" \
        --json w0415_rfile_bench_${label}_ranks${n}_${J}.json \
        || echo "*** ${label}: ${n} ranks failed"
    echo "(${label}: $(( $(date +%s) - t )) s including set-up and compiling)"
}

run fwhm               16 --config fwhm  --thetas W0415_thetas_fwhm.npy
run rfile              16 --config rfile --thetas W0415_thetas_rfile.npy
run rfile_scale1       16 --config rfile --thetas W0415_thetas_rfile.npy --fixed-scale
run rfile_nopix        16 --config rfile --thetas W0415_thetas_rfile.npy --no-pixel
run rfile_scale1_nopix 16 --config rfile --thetas W0415_thetas_rfile.npy --fixed-scale --no-pixel
run fwhm_1rank          1 --config fwhm  --thetas W0415_thetas_fwhm.npy
run rfile_1rank         1 --config rfile --thetas W0415_thetas_rfile.npy
