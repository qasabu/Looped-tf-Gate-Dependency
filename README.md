# Looped transformers with gates

The looped transformer of Fan et al., ["Looped Transformers for Length Generalization"](https://arxiv.org/abs/2409.15647) (ICLR 2025), rewritten for our gate experiments. In every loop a gate z decides how much of the block's new output replaces the state:

```
h_new = (1 - z) * h_prev + z * proposal
```

The gate `none` (z = 1) is the original model.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. `make setup`. It installs PyTorch's CUDA 13.0 build if `nvidia-smi` finds a GPU, otherwise the CPU build (on macOS that one uses the Apple GPU), and prints the device it will train on. `TORCH=cpu` or `TORCH=cu130` picks the build yourself.
3. `make smoke` checks that everything works.

The CUDA build needs a Turing or newer GPU and a driver for CUDA 13.0 or higher (`nvidia-smi` shows the version).

## Commands

| command | what it does |
|---|---|
| `make setup [TORCH=auto]` | create `.venv` with the CUDA or the CPU build of torch |
| `make smoke` | every gate on parity for 50 steps on CPU, plus the tests. Run it before you push |
| `make run-gate GATE= TASK= [SEEDS=1 STEPS= SKIP_DONE=]` | train and evaluate on this machine |
| `make plots` | rebuild all figures from `results/` |
| `make cluster-setup`, `cluster-run`, `cluster-status`, `cluster-fetch` | see [Cluster](#cluster) |

- `GATE`: a file name in `looped/gates/` (`none`, `input_only`, `step_only`, `state_only`, `state_input`), a comma-separated list, or `all`.
- `TASK`: `parity`, `copy`, `addition`, `binary_sum`, `multiplication` or `unique_set`, a comma-separated list, or `all`. On the cluster exactly one.
- `SEEDS=3` runs seeds 0, 1 and 2.
- `STEPS=N` trains N steps instead of 100001 and writes to `results/steps_N/`, so it never overwrites a full run. The curriculum adds one digit every `curriculum_interval` steps (see `configs/`), so a short run may never see the longest training inputs: on parity they come at step 9500.
- `SKIP_DONE=1` skips runs that already have a `metrics.json`, to continue an interrupted sweep. Without it, a run is repeated and overwrites its folder.

A full run takes hours on a GPU (see the table under [Cluster](#cluster)). On a laptop, test with `STEPS`.

## Code

```
Makefile              all commands
configs/<task>.yaml   model, training and evaluation settings of each task
looped/
  model.py            LoopedTransformer: embedding, the loop with input injection and gate, read-out
  block.py            GPT-2-style transformer stack in plain PyTorch, without positional encoding
  gates/              one file per gate; base.py defines the Gate interface
    none.py           no gate: the original model
    input_only.py     z = sigmoid(W x_emb + b)
    step_only.py      z = sigmoid(W s(k) + b), s(k) = sinusoidal encoding of loop k
    state_only.py     z = sigmoid(W h_prev + b)
    state_input.py    z = sigmoid(W_h h_prev + W_x x_emb + b)
  tasks/              one file per task; __init__.py registers them in TASKS
  train.py            training: curriculum, AdamW, cosine learning rate, optional EMA
  evaluate.py         accuracy under four stopping rules, and per-loop curves
  plots.py            all figures
  run.py              one run: train, evaluate, save, update the figures
  cli.py              several runs in a row, called by make
tests/                checks block.py against Hugging Face GPT-2
cluster/              Slurm job script, and the template for cluster/config.env
```

## Results

```
results/<task>/<gate>/seed<k>/
  config.yaml       the settings of the run
  train_log.csv     step, loss, curriculum length, learning rate; every 100 steps
  metrics.json      accuracy per input length, and per-loop curves
  model.pt          the trained weights (the EMA weights if `ema: true`)
results/<task>/compare.png     all gates on one task
results/summary.png, .csv      every task and gate at the paper's test length
results/steps_<N>/             the same for runs with STEPS=N
```

The figures are rebuilt after every run. A gate has the same color in every figure; with several seeds, the line is the mean and the band spans the lowest to the highest seed.

Accuracy is exact match: an example counts only if every answer position is right. The evaluation runs twice the loops a task needs and reads the answer with four stopping rules:

| rule | the answer is read |
|---|---|
| `oracle` | at loop T(n), the number of loops the task assigns to length n |
| `batch_confidence` | at the one loop where the model is most confident on average |
| `example_confidence` | at each example's own most confident loop |
| `converged` | at the first loop where the state changes by less than `converge_eps`, else at the last |

The panels of `compare.png`:

1. Accuracy by input length with `oracle` stopping. Grey band: training lengths; dashed line: the paper's test length.
2. The same with `example_confidence` stopping.
3. At the paper's test length: accuracy after each loop.
4. The same length: relative size of the state update in each loop.
5. The same length: mean gate value in each loop.
6. Training loss.

In panels 3 to 5 the dotted line marks T(n). A run without a `metrics.json` has not finished and shows only as a thin line in panel 6. `summary.png` shows the `example_confidence` accuracy; `summary.csv` has all four rules, as mean and std over seeds.

## Adding a gate

1. Create `looped/gates/<name>.py`. The file name is the gate's name; nothing has to be registered.
2. Define exactly one subclass of `Gate`. Its `forward(h_prev, proposal, x_emb, step)` returns z in [0, 1] with shape (B, T, d) or (B, T, 1), or `None` for no gate.
3. Set the bias of its last linear layer to `GATE_BIAS_INIT`, so that training starts close to the ungated model.
4. Run `make smoke`, then a short run such as `make run-gate GATE=<name> TASK=parity STEPS=2000`.

A gate only computes z: `model.py`, `train.py` and `evaluate.py` stay unchanged. Example, `looped/gates/proposal_only.py`:

```python
"""z = sigmoid(W proposal + b): the gate depends only on the block's new output."""

import torch
import torch.nn as nn

from looped.gates.base import GATE_BIAS_INIT, Gate


class ProposalOnlyGate(Gate):
    def __init__(self, d_model):
        super().__init__(d_model)
        self.linear = nn.Linear(d_model, d_model)
        nn.init.constant_(self.linear.bias, GATE_BIAS_INIT)

    def forward(self, h_prev, proposal, x_emb, step):
        return torch.sigmoid(self.linear(proposal))
```

## Adding a task

1. Create `looped/tasks/<name>.py` with `VOCAB_SIZE`, `EMBEDDING` (`"onehot_linear"` or `"table"`) and `make_batch(batch_size, min_digits, max_digits) -> Batch`. `max_digits` is inclusive.
2. Register it in `TASKS` in `looped/tasks/__init__.py`.
3. Add `configs/<name>.yaml`: copy an existing config and adjust it.

## Cluster

The ETH D-INFK student cluster, driven by ssh from your machine. Our group has 480 GPU hours for the whole project, so test locally with `STEPS` first.

One-time setup:

1. On the ETH VPN, `ssh <login>@student-cluster.inf.ethz.ch` must work without a password. If it asks for one, run `ssh-copy-id <login>@student-cluster.inf.ethz.ch` once.
2. `cp cluster/config.example.env cluster/config.env` and fill it in. Git ignores it.
3. `make cluster-setup` clones this repo into `CLUSTER_DIR`, installs uv and creates the environment.
4. Optional: log in to wandb there (`cd` into `CLUSTER_DIR`, then `uv run --extra cu130 wandb login`). Without it, jobs log offline; upload them later with `uv run --extra cu130 wandb sync wandb/offline-*`.

| command | what it does |
|---|---|
| `make cluster-run TASK= [GATE= SEEDS=1 STEPS= SKIP_DONE= TIME=04:00:00]` | queue one job on one task: the gates in `GATE`, or every gate, one run after another |
| `make cluster-status` | the queue and the end of the newest job log |
| `make cluster-fetch` | copy the cluster's `results/` here and rebuild the figures, including the loss of a run in progress |

The cluster only gets code from GitHub: `make cluster-run` switches the cluster's copy to the branch you are on, at its last pushed commit. It refuses to start:

- without `TASK`, or with more than one task. Queue one job per task.
- while you have unpushed commits.
- while one of your jobs still runs or waits on other code, because a job reads gates and configs while it runs. Wait, or cancel them on the cluster with `scancel <job id>`.

Examples:

- `make cluster-run TASK=parity GATE=state_only`: one run, about 2 hours.
- `make cluster-run TASK=parity GATE=state_only STEPS=30000`: a shorter run, written to `results/steps_30000/`.
- `make cluster-run TASK=parity TIME=12:00:00`: every gate on parity, about 9 hours. If the job is killed, the same command with `SKIP_DONE=1` continues it; only the run in progress is lost.

Hours per run on an RTX 5060 Ti with the gate `none`; other gates take up to 15% longer. A job is killed at `TIME` (at most 7 days), and a job that hangs uses GPU hours until then, so set `TIME` a little above the job's total.

| parity | copy | binary_sum | unique_set | addition | multiplication |
|---|---|---|---|---|---|
| 1.7 | 2.2 | 2.3 | 2.9 | 3.2 | 4.7 |

Things to know:

- `CLUSTER_GPU` must be `5060ti` or `2080ti`: the CUDA 13 build does not run on the GTX 1080 Ti.
- Per user: 1 running and 2 waiting jobs, 1 GPU, 24 GiB RAM. A run needs up to 5 GiB of GPU memory.
- Never train on the login node, and never edit files in the cluster's copy: change them here, commit and push.
- The repo, environment and results live in `/scratch/users/<login>` (100 GiB, not backed up); home has only 20 GiB.
- Access and data are deleted when the course ends, so run `make cluster-fetch` regularly.

## wandb

Runs log to the wandb project `looped-tf-gates` as `<task>/<gate>/seed<k>`: the training curves, and at the end the accuracies and `compare.png`. Log in once with `uv run --extra cpu wandb login` (or `--extra cu130`). `WANDB_PROJECT` and `WANDB_ENTITY` change where runs go; `WANDB_MODE=disabled` turns logging off and `WANDB_MODE=offline` keeps it on disk. `make smoke` never logs.

## The paper's setup

The configs are those of the code Fan et al. released, so the gate `none` with unchanged configs is the paper's model: `make cluster-run TASK=parity GATE=none` reproduces it on parity. Fan et al. report near 100% exact-match accuracy with oracle stopping at these test lengths:

| task | test length | training lengths |
|---|---|---|
| parity | 40 | 1 to 20 |
| copy | 30 | 1 to 19 |
| addition | 30 | 1 to 19 |
| binary_sum | 24 | 1 to 19 |
| multiplication | 15 | 1 to 11 |
| unique_set | 30 | 1 to 19 |

For multiplication, the length is that of the second operand; the first has 1 or 2 digits in training and 2 at test. EMA is off, as in the original configs, although the paper reports that it helps on parity and binary_sum (`ema: true` turns it on). The original code is under the git tag `fan-original`; it calls `binary_sum` `sum_reverse`, `multiplication` `multi` and `unique_set` `dict`.
