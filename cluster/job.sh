#!/bin/bash
# One Slurm job that runs several configs one after another, because the cluster allows only
# one running job per user. Do not submit it by hand: `make cluster-run` does that. It passes
# the account, the time limit and the GPU type to sbatch, and these variables to the job:
#
#   CLUSTER_DIR  the repo on the cluster's scratch disk
#   GATE         a gate name, or empty for every gate
#   TASKS        a comma-separated list of tasks, "all", or empty for parity only
#   SEEDS        number of seeds
#   STEPS        training steps, or empty for the config's value
#   HOLD         loops after the task's own loop that are also trained, or empty for none
#   STOP         extra loops in which the gate is trained to stay closed, or empty for no stop loss
#   SKIP_DONE    non-empty: do not repeat runs that already finished
#
# Results go to $CLUSTER_DIR/results, the job log to $CLUSTER_DIR/logs/slurm-<job id>.out.
set -euo pipefail

cd "$CLUSTER_DIR"
export PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts uv

echo "Job ${SLURM_JOB_ID:-?} on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# Without a wandb login the runs are logged offline and can be uploaded later (see README).
if [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs "api.wandb.ai" "$HOME/.netrc"; then
    echo "No wandb login on the cluster: logging offline."
    export WANDB_MODE="${WANDB_MODE:-offline}"
fi

options="--seeds ${SEEDS:-1}"
if [ -n "${TASKS:-}" ]; then
    options="$options --tasks $TASKS"
fi
if [ -n "${STEPS:-}" ]; then
    options="$options --steps $STEPS"
fi
if [ -n "${HOLD:-}" ]; then
    options="$options --hold $HOLD"
fi
if [ -n "${STOP:-}" ]; then
    options="$options --stop $STOP"
fi
if [ -n "${SKIP_DONE:-}" ]; then
    options="$options --skip-done"
fi

if [ -n "${GATE:-}" ]; then
    uv run --extra cu130 python -m looped.cli run-gate --gate "$GATE" $options
else
    uv run --extra cu130 python -m looped.cli run-all $options
fi

echo "Finished $(date)"
