# Looped transformers with gates on the state update. See README.md.
#
# Local:    make setup | smoke | run-gate | plots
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
TASK ?=
SEEDS ?= 1
STEPS ?=
SKIP_DONE ?=

# The gates (one file each in looped/gates/) and the tasks (one config each), for error messages.
GATE_NAMES = $(filter-out base __init__,$(basename $(notdir $(wildcard looped/gates/*.py))))
TASK_NAMES = $(basename $(notdir $(wildcard configs/*.yaml)))

.PHONY: setup smoke run-gate plots cluster-check cluster-setup cluster-run cluster-status cluster-fetch

setup:
	uv sync --extra $(EXTRA)
	@$(PYTHON) -m looped.cli env

# Every gate on parity for 50 steps on CPU, plus the tests.
smoke:
	$(PYTHON) -m looped.cli run-gate --gate all --tasks parity --smoke
	uv run --extra $(EXTRA) --group check pytest tests/ -q

# Train and evaluate on this machine. GATE and TASK each take a name, a comma-separated list, or all.
run-gate:
	@test -n "$(GATE)" -a -n "$(TASK)" || { \
		echo "make run-gate needs GATE= and TASK=, for example: make run-gate GATE=state_only TASK=parity STEPS=2000"; \
		echo "Gates: $(GATE_NAMES)"; echo "Tasks: $(TASK_NAMES)"; exit 1; }
	$(PYTHON) -m looped.cli run-gate --gate $(GATE) --tasks $(TASK) --seeds $(SEEDS) $(if $(STEPS),--steps $(STEPS)) $(if $(SKIP_DONE),--skip-done)

# Runs and cluster-fetch rebuild the figures themselves; this is for after you changed or deleted runs.
plots:
	$(PYTHON) -m looped.plots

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
# The branch you are on and its last commit: cluster-run has the cluster run exactly this.
BRANCH = $(shell git rev-parse --abbrev-ref HEAD)
COMMIT = $(shell git rev-parse HEAD)

cluster-check:
	@test -f cluster/config.env || { echo "Copy cluster/config.example.env to cluster/config.env and fill it in."; exit 1; }
	@test -n "$(CLUSTER_HOST)" -a -n "$(CLUSTER_USER)" -a -n "$(CLUSTER_ACCOUNT)" -a -n "$(CLUSTER_DIR)" -a -n "$(CLUSTER_GPU)" \
		|| { echo "cluster/config.env must set CLUSTER_HOST, CLUSTER_USER, CLUSTER_ACCOUNT, CLUSTER_DIR and CLUSTER_GPU."; exit 1; }
	@case "$(CLUSTER_GPU)" in *1080*) echo "CLUSTER_GPU=$(CLUSTER_GPU): the CUDA 13 build does not run on the GTX 1080 Ti. Use 5060ti or 2080ti."; exit 1;; esac

# One-time: clone the repo to scratch, install uv if it is missing, create the environment.
# It does not change the code there afterwards; only cluster-run does.
cluster-setup: cluster-check
	$(CLUSTER_SSH) 'set -e; export PATH="$$HOME/.local/bin:$$PATH"; \
		command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh; \
		test -d $(CLUSTER_DIR)/.git || git clone $(REPO_URL) $(CLUSTER_DIR); \
		cd $(CLUSTER_DIR) && uv sync --extra cu130'

# Queue one job that trains exactly one TASK: the gates in GATE, or every gate, one run after another.
# The cluster runs the branch you are on, at your last pushed commit. A job reads gates and configs
# while it runs, so the cluster's code is not changed while one of your jobs runs or waits on other code.
# No CPU or memory request: the cluster assigns both per GPU and rejects a job that sets --cpus-per-task.
cluster-run: cluster-check
	@test "$(words $(TASK))" = 1 -a -n "$(filter $(TASK),$(TASK_NAMES))" || { \
		echo "make cluster-run needs TASK= with exactly one task: $(TASK_NAMES)"; \
		echo "A job trains one task; queue one job per task. For example: make cluster-run TASK=parity GATE=none"; \
		exit 1; }
	@test "$(BRANCH)" != HEAD \
		|| { echo "You are on no branch. Switch to the branch the cluster should run: git switch <branch>"; exit 1; }
	@git rev-parse -q --verify refs/remotes/origin/$(BRANCH) >/dev/null \
		|| { echo "Branch $(BRANCH) is not on GitHub, and the cluster only sees GitHub. Run: git push -u origin $(BRANCH)"; exit 1; }
	@test -z "$$(git log --oneline origin/$(BRANCH)..HEAD)" \
		|| { echo "Branch $(BRANCH) has commits that are not pushed. The cluster only sees pushed code: run git push first."; exit 1; }
	@test -z "$$(git status --porcelain)" \
		|| echo "Note: your uncommitted changes stay on this machine. The cluster runs your last pushed commit."
	$(CLUSTER_SSH) 'set -e; cd $(CLUSTER_DIR); git fetch -q origin; \
		test "$$(git rev-parse origin/$(BRANCH))" = $(COMMIT) \
			|| { echo "On GitHub, $(BRANCH) is not at your last commit. Run git pull, then make cluster-run again."; exit 1; }; \
		jobs=$$(squeue -h -u $(CLUSTER_USER) -n looped -o %i | xargs); \
		if [ "$$(git rev-parse HEAD)" != $(COMMIT) ] && [ -n "$$jobs" ]; then \
			echo "Your jobs $$jobs run or wait on the code the cluster has now: $$(git log -1 --format="%h %s")"; \
			echo "Changing the code would change it under them. Queue this when they are done (make cluster-status),"; \
			echo "or cancel them on the cluster with scancel <job id>."; exit 1; fi; \
		test -z "$$(git status --porcelain --untracked-files=no)" \
			|| { echo "Files in $(CLUSTER_DIR) were changed on the cluster:"; git status --short --untracked-files=no; \
			     echo "The cluster runs code from GitHub only. Undo the changes there (git restore .), then try again."; exit 1; }; \
		git switch -q -C $(BRANCH) origin/$(BRANCH); \
		echo "The cluster runs $(BRANCH) at $$(git log -1 --format="%h %s")"; \
		mkdir -p logs; \
		CLUSTER_DIR=$(CLUSTER_DIR) COMMIT=$(COMMIT) GATE=$(GATE) TASK=$(TASK) SEEDS=$(SEEDS) STEPS=$(STEPS) SKIP_DONE=$(SKIP_DONE) \
		sbatch --account=$(CLUSTER_ACCOUNT) --time=$(TIME) --gpus=$(CLUSTER_GPU):1 \
			--job-name=looped --output=logs/slurm-%j.out cluster/job.sh'

# The queue, and the last lines of the newest job log.
cluster-status: cluster-check
	$(CLUSTER_SSH) 'squeue -u $(CLUSTER_USER); cd $(CLUSTER_DIR) && ls -t logs/slurm-*.out 2>/dev/null | head -n 1 | xargs -r tail -n 15'

# Copy the cluster's results into the local results folder and rebuild the figures.
cluster-fetch: cluster-check
	rsync -av $(CLUSTER_USER)@$(CLUSTER_HOST):$(CLUSTER_DIR)/results/ results/
	$(MAKE) plots
