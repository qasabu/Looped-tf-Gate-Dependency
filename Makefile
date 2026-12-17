# Looped transformers with gates on the state update. See README.md.
#
# Local:    make setup | list-gates | run-gate | run-all | reproduce | plots | smoke
# Cluster:  make cluster-setup | cluster-run | cluster-status | cluster-fetch

# TORCH picks the PyTorch build: auto = cu130 if an NVIDIA GPU answers, otherwise cpu.
TORCH ?= auto
ifeq ($(TORCH),auto)
EXTRA := $(shell nvidia-smi -L >/dev/null 2>&1 && echo cu130 || echo cpu)
else
EXTRA := $(TORCH)
endif

# Every Python call goes through this, so uv never syncs the environment to one without torch.
PYTHON := uv run --extra $(EXTRA) python

GATE ?=
# Without TASK or TASKS every command runs parity only. Name other tasks to run them
# (TASKS=copy,addition), or TASKS=all for all six: about 17 GPU hours per gate.
TASK ?=
TASKS ?=
SEEDS ?= 1
# STEPS shortens the training. These runs go to results/steps_<STEPS>/, apart from the full runs.
STEPS ?=
# HOLD is not in the paper: the answer must also be right in the HOLD loops after the task's own
# loop. These runs go to results/hold_<HOLD>/ (or results/steps_<STEPS>_hold_<HOLD>/).
HOLD ?=
# STOP is not in the paper either: the gate is trained to stay open up to the task's own loop and
# to close after it, and every training step runs STOP more loops. It needs a gate (not "none").
# These runs go to results/stop_<STOP>/ (or results/steps_<STEPS>_stop_<STOP>/).
STOP ?=
# SKIP_DONE=1 continues an interrupted sweep: runs that already finished are not repeated.
SKIP_DONE ?=

.PHONY: setup list-gates run-gate run-all reproduce plots smoke \
        cluster-check cluster-setup cluster-run cluster-status cluster-fetch

setup:
	uv sync --extra $(EXTRA)
	@$(PYTHON) -m looped.cli env

list-gates:
	@$(PYTHON) -m looped.cli list-gates

# Without GATE a menu asks for the gate, and for the task unless TASK is set. TASK=all runs all six.
run-gate:
	$(PYTHON) -m looped.cli run-gate $(if $(GATE),--gate $(GATE)) $(if $(TASK),--tasks $(TASK)) --seeds $(SEEDS) $(if $(STEPS),--steps $(STEPS)) $(if $(HOLD),--hold $(HOLD)) $(if $(STOP),--stop $(STOP)) $(if $(SKIP_DONE),--skip-done)

run-all:
	$(PYTHON) -m looped.cli run-all $(if $(TASKS),--tasks $(TASKS)) --seeds $(SEEDS) $(if $(STEPS),--steps $(STEPS)) $(if $(HOLD),--hold $(HOLD)) $(if $(STOP),--stop $(STOP)) $(if $(SKIP_DONE),--skip-done)

# Gate "none" with exactly the paper's settings: on parity, or on all six tasks with TASKS=all.
reproduce:
	$(PYTHON) -m looped.cli reproduce $(if $(TASKS),--tasks $(TASKS)) --seeds $(SEEDS) $(if $(SKIP_DONE),--skip-done)

plots:
	$(PYTHON) -m looped.plots

# Every gate on parity for 50 steps on CPU, plus the block test. About 2 minutes.
smoke:
	$(PYTHON) -m looped.cli run-all --tasks parity --smoke
	uv run --extra $(EXTRA) --group check pytest tests/ -q

# ---------------------------------------------------------------- cluster (optional)
# Settings come from cluster/config.env (copy cluster/config.example.env). The code reaches
# the cluster only through git: push locally, the cluster pulls.

-include cluster/config.env
# Time limit of a cluster job. A job ends as soon as its runs are done, but a job that hangs uses
# GPU hours until this limit, so set TIME to what the job needs (the cluster's maximum is 7-00:00:00).
TIME ?= 04:00:00
CLUSTER_SSH = ssh $(CLUSTER_USER)@$(CLUSTER_HOST)
# The clone URL of this repo, as https so the cluster needs no GitHub key for a public fork.
REPO_URL = $(shell git remote get-url origin | sed -E 's|^git@github.com:|https://github.com/|')

cluster-check:
	@test -f cluster/config.env || { echo "Copy cluster/config.example.env to cluster/config.env and fill it in."; exit 1; }
	@test -n "$(CLUSTER_HOST)" -a -n "$(CLUSTER_USER)" -a -n "$(CLUSTER_ACCOUNT)" -a -n "$(CLUSTER_DIR)" -a -n "$(CLUSTER_GPU)" \
		|| { echo "cluster/config.env must set CLUSTER_HOST, CLUSTER_USER, CLUSTER_ACCOUNT, CLUSTER_DIR and CLUSTER_GPU."; exit 1; }
	@case "$(CLUSTER_GPU)" in *1080*) echo "CLUSTER_GPU=$(CLUSTER_GPU): the CUDA 13 build does not run on the GTX 1080 Ti. Use 5060ti or 2080ti."; exit 1;; esac

# One-time: clone the repo to scratch, install uv if it is missing, create the environment.
cluster-setup: cluster-check
	$(CLUSTER_SSH) 'set -e; export PATH="$$HOME/.local/bin:$$PATH"; \
		command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh; \
		test -d $(CLUSTER_DIR)/.git || git clone $(REPO_URL) $(CLUSTER_DIR); \
		cd $(CLUSTER_DIR) && git pull --ff-only && uv sync --extra cu130'

# Pull the latest code and queue one job that runs the chosen configs one after another.
# Same variables as run-gate and run-all: GATE (empty = every gate), TASKS (empty = parity), SEEDS,
# STEPS, HOLD, STOP, SKIP_DONE; plus TIME.
# No CPU or memory request: the cluster assigns both per GPU and rejects a job that sets --cpus-per-task.
cluster-run: cluster-check
	@test -z "$$(git log --oneline @{upstream}..HEAD)" \
		|| { echo "You have commits that are not pushed. The cluster only sees pushed code: run git push first."; exit 1; }
	$(CLUSTER_SSH) 'set -e; cd $(CLUSTER_DIR) && git pull --ff-only && mkdir -p logs && \
		CLUSTER_DIR=$(CLUSTER_DIR) GATE=$(GATE) TASKS=$(TASKS) SEEDS=$(SEEDS) STEPS=$(STEPS) HOLD=$(HOLD) STOP=$(STOP) SKIP_DONE=$(SKIP_DONE) \
		sbatch --account=$(CLUSTER_ACCOUNT) --time=$(TIME) --gpus=$(CLUSTER_GPU):1 \
			--job-name=looped --output=logs/slurm-%j.out cluster/job.sh'

# The queue, and the last lines of the newest job log.
cluster-status: cluster-check
	$(CLUSTER_SSH) 'squeue -u $(CLUSTER_USER); cd $(CLUSTER_DIR) && ls -t logs/slurm-*.out 2>/dev/null | head -n 1 | xargs -r tail -n 15'

# Copy the cluster's results into the local results folder and rebuild the figures.
cluster-fetch: cluster-check
	rsync -av $(CLUSTER_USER)@$(CLUSTER_HOST):$(CLUSTER_DIR)/results/ results/
	$(MAKE) plots
