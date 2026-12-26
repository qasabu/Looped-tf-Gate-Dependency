#!/bin/bash
# One Slurm job that runs several configs one after another, because the cluster allows only
# one running job per user. Do not submit it by hand: `make cluster-run` does that. It passes
# the account, the time limit and the GPU type to sbatch, and these variables to the job:
#
#   CLUSTER_DIR  the repo on the cluster's scratch disk
#   COMMIT       the commit make cluster-run checked out there
#   GATE         a gate name, or empty for every gate
#   TASK         exactly one task
#   SEEDS        number of seeds
#   STEPS        training steps, or empty for the config's value
#   HOLD         loops after the task's own loop that are also trained, or empty for none
#   STOP         extra loops in which the gate is trained to stay closed, or empty for no stop loss
#   OWNSTOP      loops per training step when each example is read where its own gate closes, or empty
#   LOOPCOST     with OWNSTOP: what the loss adds for an example that uses all the loops, or empty for free loops
#   WRONGSTOP    with OWNSTOP: the weight of the cost on a closed gate while the answer is wrong, or empty for none
#   WINDOW       rows that attention reaches (the row itself and the rows right before it), or empty for all
#   ATTENTION    nearest: a row reads the nearest row before it that matches. Empty: the paper's attention
#   KEEP         steps between two saved and checked models; the run ends with the best one. Empty: the last model
#   SKIP_DONE    non-empty: do not repeat runs that already finished
#   PARALLEL_TEST  non-empty: train nothing; measure the speed of several runs at once on the GPU
#
# Results go to $CLUSTER_DIR/results, the job log to $CLUSTER_DIR/logs/slurm-<job id>.out.
set -euo pipefail

cd "$CLUSTER_DIR"
export PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts uv

echo "Job ${SLURM_JOB_ID:-?} on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "Code: branch $(git rev-parse --abbrev-ref HEAD), commit $(git log -1 --format='%h %s')"

# The job reads gates and configs while it runs, so it must start on the code it was queued with.
if [ "$(git rev-parse HEAD)" != "${COMMIT:-}" ]; then
    echo "The code on the cluster changed after this job was queued. Stopping; queue it again with make cluster-run."
    exit 1
fi

# One task per job, so that no job trains every task by accident.
case "${TASK:-}" in
    "" | all | *,*) echo "TASK must name exactly one task, not '${TASK:-}'. Queue jobs with make cluster-run."; exit 1 ;;
esac

# Without a wandb login the runs are logged offline and can be uploaded later (see README).
if [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs "api.wandb.ai" "$HOME/.netrc"; then
    echo "No wandb login on the cluster: logging offline."
    export WANDB_MODE="${WANDB_MODE:-offline}"
fi

# A measurement in place of the training runs: is it faster to train several runs at once?
if [ -n "${PARALLEL_TEST:-}" ]; then
    PYTHONPATH=. uv run --extra cu130 python cluster/parallel_test.py "$TASK"
    echo "Finished $(date)"
    exit 0
fi

options="--tasks $TASK --seeds ${SEEDS:-1}"
if [ -n "${STEPS:-}" ]; then
    options="$options --steps $STEPS"
fi
if [ -n "${HOLD:-}" ]; then
    options="$options --hold $HOLD"
fi
if [ -n "${STOP:-}" ]; then
    options="$options --stop $STOP"
fi
if [ -n "${OWNSTOP:-}" ]; then
    options="$options --ownstop $OWNSTOP"
fi
if [ -n "${LOOPCOST:-}" ]; then
    options="$options --loopcost $LOOPCOST"
fi
if [ -n "${WRONGSTOP:-}" ]; then
    options="$options --wrongstop $WRONGSTOP"
fi
if [ -n "${WINDOW:-}" ]; then
    options="$options --window $WINDOW"
fi
if [ -n "${ATTENTION:-}" ]; then
    options="$options --attention $ATTENTION"
fi
if [ -n "${KEEP:-}" ]; then
    options="$options --keep $KEEP"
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
