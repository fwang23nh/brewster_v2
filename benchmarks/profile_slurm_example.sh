#!/bin/bash
# Example SLURM job: per-stage CPU timings of the Fortran forward model.
# Adjust partition/account/module lines for your cluster. Run from the
# repository root after ./build, with your Brewster Python env active.
#
#   sbatch benchmarks/profile_slurm_example.sh
#
#SBATCH --job-name=brew_profile
#SBATCH --mail-type=ALL                        # Mail events: BEGIN, END, FAIL
#SBATCH --nodes=1                              # Number of nodes
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1                   # Tasks per node
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=00:30:00                        # Walltime (hh:mm:ss)
#SBATCH --output=profile_%j.log
#SBATCH --partition=core32                    # Queue/partition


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
export OMP_NUM_THREADS=1

python -m benchmarks.profile_forward --R 10000  --w1 1 --w2 15 --ngas 10 \
    --case mie_lognormal --repeat 5 --json profile_r10k_${SLURM_JOB_ID}.json

python -m benchmarks.profile_forward --R 100000 --w1 3 --w2 18 --ngas 10 \
    --case mie_lognormal --repeat 3 --json profile_r100k_${SLURM_JOB_ID}.json
