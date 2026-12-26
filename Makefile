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
# Without TASK or TASKS every local command runs parity only. Name other tasks to run them
# (TASKS=copy,addition), or TASKS=all for the paper's six. An extra task (looped/tasks/extras/,
# for example TASK=cups) is always run by its name. cluster-run needs TASK, exactly one task.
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
# OWNSTOP is not in the paper either: training without the task's loop count. Every training step
# runs OWNSTOP loops, and the loss reads each example at the loop where its own gate closes (at the
# last loop if it never closes). Not together with HOLD or STOP. These runs go to
# results/ownstop_<OWNSTOP>/ (or a combination such as results/steps_<STEPS>_ownstop_<OWNSTOP>_window_<WINDOW>/).
OWNSTOP ?=
# LOOPCOST goes with OWNSTOP: every loop before the model's own stop costs a little, so that the
# model prefers to finish in fewer loops. The value is what the loss adds for an example that uses
# all OWNSTOP loops (0.02 is small against a wrong answer). It needs a gate that acts during
# training. These runs go to results/ownstop_<OWNSTOP>_loopcost_<LOOPCOST>/ (or a combination).
LOOPCOST ?=
# WRONGSTOP goes with OWNSTOP too: a closed gate costs while the answer is wrong. With OWNSTOP
# alone, a model that stops too early is only asked for the right answer at that loop, and nothing
# asks it to go on. The value is the weight of this cost in the loss: with WRONGSTOP=1, a model
# that stands still on wrong answers in every loop pays its answer loss once more. It needs a gate
# that acts during training. These runs go to results/ownstop_<OWNSTOP>_wrongstop_<WRONGSTOP>/ (or a combination).
WRONGSTOP ?=
# WINDOW is not in the paper either: attention reaches only the row itself and the rows right
# before it, WINDOW rows in all (WINDOW=2: itself and one row before). Information then moves at
# most WINDOW - 1 rows per loop. These runs go to results/window_<WINDOW>/ (or a combination).
WINDOW ?=
# ATTENTION=nearest is not in the paper either: a row reads the nearest row before it that matches,
# in place of all rows before it. Whether a row matches is learned, so the distance is not fixed as
# with WINDOW: a row can read a row far away in one loop. Not together with WINDOW. These runs go to
# results/attention_nearest/ (or a combination).
ATTENTION ?=
# KEEP is not in the paper either: after every KEEP steps the model is saved and checked at the
# training lengths, and the run ends with the best checked model, not with the last one. A training
# that breaks late then still gives the model from before the break, and the saved models show what
# happened. One saved model per check: KEEP=1000 in a 30000-step run of parity is about 100 MB.
# These runs go to results/keep_<KEEP>/ (or a combination).
KEEP ?=
# PARALLEL_TEST=1 is for cluster-run only: the job trains nothing and measures whether several
# runs at once on the GPU are faster than one after another (cluster/parallel_test.py).
PARALLEL_TEST ?=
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
	$(PYTHON) -m looped.cli run-gate $(if $(GATE),--gate $(GATE)) $(if $(TASK),--tasks $(TASK)) --seeds $(SEEDS) $(if $(STEPS),--steps $(STEPS)) $(if $(HOLD),--hold $(HOLD)) $(if $(STOP),--stop $(STOP)) $(if $(OWNSTOP),--ownstop $(OWNSTOP)) $(if $(LOOPCOST),--loopcost $(LOOPCOST)) $(if $(WRONGSTOP),--wrongstop $(WRONGSTOP)) $(if $(WINDOW),--window $(WINDOW)) $(if $(ATTENTION),--attention $(ATTENTION)) $(if $(KEEP),--keep $(KEEP)) $(if $(SKIP_DONE),--skip-done)

run-all:
	$(PYTHON) -m looped.cli run-all $(if $(TASKS),--tasks $(TASKS)) --seeds $(SEEDS) $(if $(STEPS),--steps $(STEPS)) $(if $(HOLD),--hold $(HOLD)) $(if $(STOP),--stop $(STOP)) $(if $(OWNSTOP),--ownstop $(OWNSTOP)) $(if $(LOOPCOST),--loopcost $(LOOPCOST)) $(if $(WRONGSTOP),--wrongstop $(WRONGSTOP)) $(if $(WINDOW),--window $(WINDOW)) $(if $(ATTENTION),--attention $(ATTENTION)) $(if $(KEEP),--keep $(KEEP)) $(if $(SKIP_DONE),--skip-done)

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
# The branch you are on and its last commit: cluster-run has the cluster run exactly this.
BRANCH = $(shell git rev-parse --abbrev-ref HEAD)
COMMIT = $(shell git rev-parse HEAD)
# The tasks, one config each. cluster-run takes exactly one of them in TASK.
TASK_NAMES = $(basename $(notdir $(wildcard configs/*.yaml)))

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

# Queue one job that trains one task: the gate in GATE, or every gate one after another.
# TASK is required and names exactly one task, so that no job spends GPU hours on every task
# by accident. To run several tasks, queue one job per task.
# The cluster runs the branch you are on, at your last pushed commit. A job reads gates and configs
# while it runs, so the cluster's code is not changed while one of your jobs runs or waits on other code.
# Other variables: GATE (empty = every gate), SEEDS, STEPS, HOLD, STOP, OWNSTOP, LOOPCOST, WRONGSTOP, WINDOW, ATTENTION, KEEP, SKIP_DONE; plus TIME.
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
	@test -z "$$(git status --porcelain -- Makefile cluster)" \
		|| { echo "The Makefile or cluster/ has changes that are not committed:"; git status --short -- Makefile cluster; \
		     echo "The cluster runs the job script of your last pushed commit. That script ignores an option it does not"; \
		     echo "know and trains instead. Commit and push these changes first (or undo them), then run this again."; exit 1; }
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
		CLUSTER_DIR=$(CLUSTER_DIR) COMMIT=$(COMMIT) GATE=$(GATE) TASK=$(TASK) SEEDS=$(SEEDS) STEPS=$(STEPS) HOLD=$(HOLD) STOP=$(STOP) OWNSTOP=$(OWNSTOP) LOOPCOST=$(LOOPCOST) WRONGSTOP=$(WRONGSTOP) WINDOW=$(WINDOW) ATTENTION=$(ATTENTION) KEEP=$(KEEP) SKIP_DONE=$(SKIP_DONE) PARALLEL_TEST=$(PARALLEL_TEST) \
		sbatch --account=$(CLUSTER_ACCOUNT) --time=$(TIME) --gpus=$(CLUSTER_GPU):1 \
			--job-name=looped --output=logs/slurm-%j.out cluster/job.sh'

# The queue, and the last lines of the newest job log.
cluster-status: cluster-check
	$(CLUSTER_SSH) 'squeue -u $(CLUSTER_USER); cd $(CLUSTER_DIR) && ls -t logs/slurm-*.out 2>/dev/null | head -n 1 | xargs -r tail -n 15'

# Copy the cluster's results into the local results folder and rebuild the figures.
cluster-fetch: cluster-check
	rsync -av $(CLUSTER_USER)@$(CLUSTER_HOST):$(CLUSTER_DIR)/results/ results/
	$(MAKE) plots
