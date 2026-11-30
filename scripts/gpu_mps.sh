# Optional NVIDIA MPS (Multi-Process Service) for SLURM jobs that run several
# MPI ranks on one GPU. Source this file in a bash job script, then call
# start_gpu_mps before mpirun and pass ${MPS_MPIRUN_ARGS[@]} to mpirun:
#
#   source scripts/gpu_mps.sh
#   start_gpu_mps
#   mpirun -np N ${MPS_MPIRUN_ARGS[@]+"${MPS_MPIRUN_ARGS[@]}"} python run.py
#
# With MPS, kernels from different ranks run on the GPU at the same time
# instead of taking turns (A100, R30K: 6 ranks 447 vs 316 likelihoods/s).
# MPS is optional: Brewster never needs it. $BREWSTER_MPS chooses:
#   auto (default)  use MPS if nvidia-cuda-mps-control is installed, else run without
#   on              require MPS (stop with an error if it can't be started)
#   off             don't use MPS
# The daemon is private to the job (its own pipe/log directories) and is
# stopped when the job script exits. Uses the legacy control daemon, which
# works with CUDA 13.3 on the UH GPU nodes. Note: under MPS a fatal GPU error
# in one rank stops all ranks.

MPS_ACTIVE=0
MPS_MPIRUN_ARGS=()

stop_gpu_mps () {
    if [ "${MPS_ACTIVE}" = 1 ]; then
        echo "MPS: servers used: $(echo get_server_list | nvidia-cuda-mps-control 2>/dev/null | tr '\n' ' ')"
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        MPS_ACTIVE=0
        echo "MPS: stopped"
    fi
}

start_gpu_mps () {
    local mode="${BREWSTER_MPS:-auto}"
    if [ "${mode}" = off ]; then
        echo "MPS: off (BREWSTER_MPS=off)"
        return 0
    fi
    if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        if [ "${mode}" = on ]; then
            echo "MPS: BREWSTER_MPS=on but nvidia-cuda-mps-control was not found" >&2
            return 1
        fi
        echo "MPS: not installed on this node, running without"
        return 0
    fi
    local dir="${TMPDIR:-/tmp}/brewster_mps_${SLURM_JOB_ID:-$$}"
    export CUDA_MPS_PIPE_DIRECTORY="${dir}/pipe"
    export CUDA_MPS_LOG_DIRECTORY="${dir}/log"
    mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
    if nvidia-cuda-mps-control -d; then
        sleep 2
        MPS_ACTIVE=1
        MPS_MPIRUN_ARGS=(-x CUDA_MPS_PIPE_DIRECTORY -x CUDA_MPS_LOG_DIRECTORY)
        trap stop_gpu_mps EXIT
        echo "MPS: started (pipe ${CUDA_MPS_PIPE_DIRECTORY})"
    else
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
        if [ "${mode}" = on ]; then
            echo "MPS: failed to start" >&2
            return 1
        fi
        echo "MPS: failed to start, running without"
    fi
    return 0
}
