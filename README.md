# Looped transformers with gates

This is the looped transformer of Fan et al., ["Looped Transformers for Length Generalization"](https://arxiv.org/abs/2409.15647) (ICLR 2025), rewritten as a small codebase for our gate experiments.
In every loop a gate decides how much of the block's new output replaces the old state: `h_new = (1 - z) * h_prev + z * proposal`. The gate `none` is the original model.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Run `make setup`.

`make setup` installs PyTorch's CUDA 13.0 build if `nvidia-smi` works, otherwise the CPU build, and prints which torch and device it got. To choose yourself: `make setup TORCH=cpu` or `make setup TORCH=cu130`. On macOS the CPU build is PyPI's regular torch, which uses the Apple GPU (MPS).

The CUDA build needs a recent NVIDIA driver: `nvidia-smi` should report CUDA 13.0 or higher. It also needs a Turing or newer GPU, so the cluster's GTX 1080 Ti won't work; request `--gpus 5060ti:1` or `--gpus 2080ti:1`.

## Commands

Variables are optional; defaults are in brackets. `SEEDS` is the number of seeds: `SEEDS=3` runs seeds 0, 1 and 2.

| target | what it does |
|---|---|
| `make setup [TORCH=auto]` | create `.venv` with the CUDA 13.0 or the CPU build of torch |
| `make list-gates` | print the gates found in `looped/gates/` |
| `make run-gate [GATE= TASK=parity SEEDS=1 STEPS= HOLD= STOP= OWNSTOP= LOOPCOST= WRONGSTOP= WINDOW= ATTENTION= KEEP=]` | run one gate. Without `GATE`, a menu asks for the gate, and for the task unless `TASK` is set |
| `make run-all [TASKS=parity SEEDS=1 STEPS= HOLD= STOP= OWNSTOP= LOOPCOST= WRONGSTOP= WINDOW= ATTENTION= KEEP=]` | every gate x every chosen task x every seed |
| `make reproduce [TASKS=parity SEEDS=1]` | gate `none` with exactly the paper's settings, then a table of accuracy at the paper's test length |
| `make plots` | rebuild all figures from `results/`, and from each folder of runs with `STEPS`, `HOLD`, `STOP`, `OWNSTOP`, `LOOPCOST`, `WRONGSTOP`, `WINDOW`, `ATTENTION` or `KEEP` |
| `make smoke` | every gate on parity for 50 steps on CPU, plus the block test. Under a minute |

**Without `TASK` or `TASKS`, every local command runs parity only;** `make cluster-run` refuses to start without `TASK` (see [Running on the cluster](#running-on-the-cluster)). The other tasks must be asked for by name, so that nobody spends GPU hours on them by accident: one gate on all six tasks takes about 17 hours on the cluster. Locally, `TASK` and `TASKS` take one task, a comma-separated list such as `TASKS=parity,copy`, or `all`. `all` means the paper's six tasks; an [extra task](#extra-tasks) such as `cups` is always run by its name.

`STEPS` overrides the number of training steps (100001 in the configs). These shortened runs are written to `results/steps_<STEPS>/`, apart from the full runs.

`HOLD` is our addition and not in the paper. The paper's loss reads each example only after loop T(n), the number of loops its task assigns, so nothing trains the model to keep its answer in the loops after that. With `HOLD=H` the loss is the mean over the read-outs after the loops T(n), T(n)+1, ..., T(n)+H, and every training step runs H more loops. On parity, `HOLD=10` makes a training step about 1.6 times as long. These runs are written to `results/hold_<H>/`, or to `results/steps_<STEPS>_hold_<H>/` together with `STEPS`. The evaluation is the same for all runs, and `make reproduce` never uses `HOLD`.

`STOP` is our addition too. It trains the gate as a "finished" signal: the answer keeps the paper's loss at loop T(n), and a second term compares the gate with a target on the answer positions, open (1) in the loops up to T(n) and closed (0) in every loop after. A closed gate freezes the row, so the answer stays without a loss on it. With `STOP=S` every training step runs S more loops, so that the longest example also sees S closed loops. The loss is the answer loss plus the stop loss; `train_log.csv` has both parts as extra columns. `STOP` needs a gate: `make run-gate GATE=stop STOP=10`. With `run-all` the gate `none` is left out. These runs are written to `results/stop_<S>/`, or to `results/steps_<STEPS>_stop_<S>/` together with `STEPS`, and `make reproduce` never uses `STOP`.

`OWNSTOP` is our addition as well, and it takes the loop count T(n) out of the training. With `OWNSTOP=K` every training step runs K loops for every example, and the loss reads each example at the loop where its own gate closes: the first loop in which the gate value on its answer positions is below 0.5, the same rule as the stopping rule `gate_closed`. An example whose gate never closes is read at loop K. So the model decides how many loops an input gets, and the training uses neither the input's length nor its step count. K only has to leave room for the longest training input. A model trained this way may be slower than T(n), because nothing asks it to finish by loop T(n). The evaluation therefore gives the stopping rule `gate_closed` more loops for such a run: K / T(longest training length) times T(n), plus 20. The longest training length is the one the run reached: 20 bits for parity, or 8 bits with `STEPS=4000`. The other four stopping rules still see twice T(n) loops, so they can be too early for a slow model. It is made for the gates `fixed_point` and `fixed_point_at_test` together with `WINDOW`: `make run-gate GATE=fixed_point OWNSTOP=30 WINDOW=2`. With a gate that never closes during training, such as `none` or `fixed_point_at_test`, every example is read at loop K, which is training with a fixed number of loops. `OWNSTOP` cannot be combined with `HOLD` or `STOP`, because both use T(n). `train_log.csv` gets two extra columns: the share of examples whose gate closed, and the mean loop at which they closed. These runs are written to `results/ownstop_<K>/`, or to a combination such as `results/steps_<STEPS>_ownstop_<K>_window_<W>/`, and `make reproduce` never uses `OWNSTOP`. Training a looped model until its own fixed-point stop, without a step count, follows Movahedi et al., "Fixed-Point Reasoners" ([arXiv 2606.18206](https://arxiv.org/abs/2606.18206)).

`LOOPCOST` goes with `OWNSTOP` and gives the loops a price. With `OWNSTOP` alone nothing asks the model to be fast: it may use any number of the K loops. With `LOOPCOST=C` the loss is the answer loss plus C times the share of the K loops that the example used before its gate closed. An example that uses all K loops pays C, and one that stops after half of them pays C / 2. Being right stays the main goal as long as C is small against the loss of wrong answers: a parity model that guesses every answer has an answer loss of about 0.06, because the loss is a mean over the answer row and the padding rows of the batch. 0.02 is a starting value. The loops used are computed from the gate values, because the loop where the gate closes is a whole number and has no gradient. With z_k the gate value in loop k, an example is still running in loop k with the weight z_1 z_2 ... z_k, and the loops used are the sum of these weights over the K loops. The idea of a cost per step of computation comes from the ponder cost of Adaptive Computation Time (Graves, [arXiv 1603.08983](https://arxiv.org/abs/1603.08983)). The task's loop count T(n) is still not used. `LOOPCOST` needs a gate that gives values during training, so not `none` or `fixed_point_at_test`; with `run-all` these two are left out. The gate `fixed_point` is a steep function of how far the state moves: far above its threshold the gate value is flat at 1, and the cost has no gradient there. With this gate the cost acts in the loops in which the movement is near the threshold. `train_log.csv` gets two more columns, the answer loss and the mean loops used, and its `loss` column is the sum. Example: `make run-gate GATE=fixed_point OWNSTOP=40 LOOPCOST=0.02 WINDOW=2`. These runs are written to `results/ownstop_<K>_loopcost_<C>/`, or to a combination such as `results/steps_<STEPS>_ownstop_<K>_loopcost_<C>_window_<W>/`, and `make reproduce` never uses `LOOPCOST`.

`WRONGSTOP` goes with `OWNSTOP` too and makes a stop on a wrong answer cost. With `OWNSTOP` the loss takes the loop where the gate closes as given. A model that stops too early is then asked for the right answer at a loop where the answer cannot be yet, and nothing asks it to go on; with `LOOPCOST` the early stop is even cheaper. With `WRONGSTOP=W` the loss gets one more term, W times this number: for every loop and every answer and padding row, how closed the example's gate is in that loop (1 - z, with z the gate value) times the cross-entropy read at that row in that loop, as a mean over all loops and rows. No gradient goes through the cross-entropy, so the term does not train the answer. It can only ask the gate to stay open, which for the gate `fixed_point` means that the block is asked to keep moving the state. The term is zero while the gate is open, whatever the answer, and zero once the gate is closed on a right answer, so it does not pull on a model that works. If a model stands still on wrong answers in every loop, the term is its answer loss. The loop cost asks to stop sooner, this term not before the answer is right. It uses the labels, as every loss does, and not the task's loop count T(n); at test time nothing changes. `WRONGSTOP` needs a gate that gives values during training, as `LOOPCOST` does, and it can be used with or without `LOOPCOST`. `train_log.csv` gets the answer loss and the value of the term (`wrong_stop`) as columns, and its `loss` column is the sum. Example: `make run-gate GATE=fixed_point OWNSTOP=40 LOOPCOST=0.02 WRONGSTOP=1 WINDOW=2`. These runs are written to `results/ownstop_<K>_wrongstop_<W>/`, or to a combination such as `results/steps_<STEPS>_ownstop_<K>_loopcost_<C>_wrongstop_<W>_window_<W>/`, and `make reproduce` never uses `WRONGSTOP`. The code is `wrong_stop` in `looped/train.py`.

`WINDOW` is our addition as well, and it changes the block, not the loss. In the paper's block a row reads all rows before it, so one loop can use the whole input. With `WINDOW=W` a row reads only itself and the W - 1 rows right before it (`WINDOW=2`: itself and one row before), so information moves at most W - 1 rows per loop and a longer input needs more loops. Rows before the start of the sequence are replaced by one learned vector, so that the first rows can tell that nothing comes before them. With `WINDOW=2` the last row can see all n bits of a parity input after exactly n loops. These runs are written to `results/window_<W>/`, or to a combination such as `results/steps_<STEPS>_hold_<H>_window_<W>/`, and `make reproduce` never uses `WINDOW`. The code is in `looped/block.py`.

`ATTENTION=nearest` is our addition as well, and like `WINDOW` it changes the block, not the loss. `WINDOW` sets by hand how far a row reads. With `ATTENTION=nearest` the model learns which row to read: each attention head of a row asks the rows before it one after another, the nearest first, and reads the first one that matches. Whether row j matches for row i is a probability, p = sigmoid(query of row i x key of row j / sqrt(head size)). It comes from the content of the two rows and not from their distance. The weight of row j is p times the product of (1 - p) over the rows between j and i. If every row matches, a row reads exactly the row before it, as with `WINDOW=2`. If the rows between do not match, a row reads a row far away in one loop, so information is not limited to one row per loop. If no row matches, the row reads one learned vector, as the rows before the start of the sequence with `WINDOW`; the first row always reads it. A row does not read itself here: its own state reaches it through the residual connection. Only the order of the rows is used, and no position number and no length. At the start of a training every match is about 0.5: a row then reads the row before it with the weight 1/2, the one before that with 1/4, and so on. This is the geometric attention of the Neural Data Router (Csordás et al., [arXiv 2110.07732](https://arxiv.org/abs/2110.07732)) in one direction, which is also called stick-breaking attention (Tan et al., [arXiv 2410.17980](https://arxiv.org/abs/2410.17980)). `ATTENTION` cannot be combined with `WINDOW`. Example: `make run-gate GATE=fixed_point OWNSTOP=40 LOOPCOST=0.02 ATTENTION=nearest`. These runs are written to `results/attention_nearest/`, or to a combination such as `results/steps_<STEPS>_ownstop_<K>_loopcost_<C>_attention_nearest/`, and `make reproduce` never uses `ATTENTION`. The code is `nearest_match` in `looped/block.py`.

`KEEP` is our addition as well, and it changes neither the loss nor the block: it changes which model a run ends with. A training can get worse late and not recover, and then the model of the last step is not the best one the run had. With `KEEP=N` the model is saved and checked after every N steps and after the last step, and the run ends with the model of the best check (the latest one if several are equally good). The check is the exact-match accuracy at the training lengths, with 100 fixed inputs per length, read where the training reads the answer: at the model's own stop with `OWNSTOP`, at loop T(n) otherwise. It uses no input longer than the training has, so it is no hint about the test lengths. The checks do not change the training: a run draws the same batches with and without `KEEP`. The run folder gets `checks.csv` (the step and the accuracy of every check) and `checkpoints/step_<n>.pt` (every checked model, also the ones after a break), and `model.pt` and `metrics.json` belong to the kept model; `metrics.json` names its step as `kept_step`. One model is saved per check: for parity, `KEEP=1000` in a 30,000-step run is about 100 MB. These runs are written to `results/keep_<N>/`, or to a combination such as `results/steps_<STEPS>_ownstop_<K>_keep_<N>/`, and `make reproduce` never uses `KEEP`. The code is in `train` in `looped/train.py` and `check_accuracy` in `looped/evaluate.py`.

`run-gate`, `run-all` and `reproduce` also take `SKIP_DONE=1`: runs that already finished (their folder has a `metrics.json`) are not repeated. Use it to continue a sweep that was interrupted. Without it, a run is always done again and overwrites its folder, which is what you want after changing a gate's code.

One run without make:

```
uv run --extra cu130 python -m looped.run --task parity --gate state_only --seed 0 [--steps N] [--hold H] [--stop S] [--window W] [--attention nearest] [--smoke]
```

Use `--extra cpu` on a machine without an NVIDIA GPU. A full run takes 100001 steps and several hours on a GPU; see the timings under "Running on the cluster".

## Where things live

```
Makefile               all commands
configs/<task>.yaml    model size, training settings and evaluation settings of each task
looped/
  block.py             GPT-2-style transformer stack in plain PyTorch, no positional encoding; optional attention window or nearest-match attention
  model.py             LoopedTransformer: embedding, loop with input injection + gate, read-out
  gates/
    __init__.py        finds the gate files: available_gates(), build_gate()
    base.py            the Gate interface
    none.py            no gate = the original model
    state_only.py      z = sigmoid(W h_prev + b)
    stop.py            z = sigmoid(MLP([h_prev, proposal])), one value per row; made for STOP=
    fixed_point.py     z = 1 while any row of the sequence still moves, 0 once all rows rest; no weights
    fixed_point_at_test.py   the gate fixed_point, switched on only after training; made for OWNSTOP=
  tasks/
    __init__.py        Batch dataclass and TASKS = {"parity": parity, ...}
    parity.py  copy.py  addition.py  binary_sum.py  multiplication.py  unique_set.py
    extras/            tasks that are not in the paper: EXTRA_TASKS = {"cups": cups, ...}
      cups.py          the cup game: where is the ball after the swaps? With junk rows
      cups_switch.py   the cup game with moves that are switched off
  train.py             training loop: curriculum, AdamW, cosine learning-rate decay, EMA
  evaluate.py          accuracy under five stopping rules and per-loop curves
  plots.py             all figures
  run.py               one run: train -> evaluate -> save -> refresh figures
  cli.py               several runs: list gates, menu, run-all loop
tests/
  test_block_matches_gpt2.py   checks block.py against Hugging Face GPT-2
  test_*.py                    the hold loss, the stop loss, the attention window, nearest-match attention, the gate `fixed_point`, the loop cost, the cost of a wrong stop, compare_all.png, KEEP, the training log, the cup game
cluster/
  job.sh               Slurm job script, submitted by `make cluster-run`
  parallel_test.py     measures whether several runs at once on one GPU are faster than one after another
  config.example.env   template for your own cluster/config.env
results/               created by runs, not in git
results_smoke/         created by `make smoke`, not in git
```

## Results

Every run writes one folder. Running the same task, gate and seed again overwrites it.

```
results/<task>/<gate>/seed<k>/
  config.yaml      the settings of the run, including gate and seed
  train_log.csv    step, loss, current max digits, learning rate, gradient norm of the step and the largest gradient norm since the row before (one row every 100 steps); with STOP also the two parts of the loss, with OWNSTOP how many gates closed and at which loop, with LOOPCOST also the answer loss and the loops used, with WRONGSTOP the answer loss and the value of that term
  metrics.json     accuracy per input length, per-loop curves, and where the gate closed
  model.pt         the trained weights (the EMA weights if `ema: true`; with KEEP the weights of the best check)
  checks.csv       only with KEEP: the step and the accuracy of every check
  checkpoints/     only with KEEP: step_<n>.pt, the model at every check
results/<task>/compare.png
results/<task>/compare_all.png   only if the task also has runs with HOLD, STOP, OWNSTOP, WINDOW, ATTENTION or KEEP: all of them in one figure
results/<task>/training.png      the training logs of the task's runs: one panel for each column of train_log.csv
results/summary.png
results/summary.csv
results/steps_<N>/            the same layout and figures, for runs shortened with STEPS=N
results/hold_<H>/             the same, for runs trained with HOLD=H
results/stop_<S>/             the same, for runs trained with STOP=S
results/ownstop_<K>/          the same, for runs trained with OWNSTOP=K
results/window_<W>/           the same, for runs with the attention window WINDOW=W
results/attention_nearest/    the same, for runs with nearest-match attention (ATTENTION=nearest)
results/keep_<N>/             the same, for runs that end with their best checked model (KEEP=N)
results/steps_<N>_hold_<H>/   the same, for runs with several of these (always in the order steps, hold, stop, ownstop, loopcost, wrongstop, window, attention, keep)
```

A run with `STEPS`, `HOLD`, `STOP`, `OWNSTOP`, `LOOPCOST`, `WRONGSTOP`, `WINDOW`, `ATTENTION` or `KEEP` never overwrites a run with the paper's training, and `compare.png` and the summary never mix runs that were trained differently. The title of `compare.png` names the setting, for example "(training: steps 30000, hold 10)". To keep a finished run safe from being overwritten at all, copy its folder to `baselines/`: git ignores that folder and no command writes to it.

After every run, the task's `compare.png` and the summary are rebuilt from all runs found under `results/`. Lines are gates, and a gate has the same color in every figure. Up to five seeds of a gate are one thin line each, so that seeds which disagree stay visible. With more seeds the line is the mean and the band reaches from the lowest to the highest seed.

Accuracy is always exact match: an example counts only if every answer position is right. The evaluation runs twice the loops the task needs and reports five stopping rules:

| rule | where the answer is read |
|---|---|
| `oracle` | at loop T(n), the number of loops the task assigns to length n |
| `batch_confidence` | at one loop for all examples: the one where the model is most confident on average |
| `example_confidence` | at each example's own most confident loop |
| `converged` | at the first loop where the state of the answer positions changes by less than `converge_eps`, else the last loop |
| `gate_closed` | at the first loop where the example's gate is closed (its mean over the answer positions is below 0.5). An example whose gate never closes counts as wrong |

`gate_closed` is the model's own stop: nothing outside the model decides when the answer is read. An example counts only if its gate closed and the answer is right in that loop, so a model whose gate never closes has an accuracy of 0, even if its answer is right. The rule needs a gate that closes when the model has finished, such as `fixed_point` or `stop`. For this rule alone the evaluation runs at least 20 loops after T(n): twice the loops is too few on short inputs for a gate to close (2 loops at length 1). The other four rules still see only twice the loops. `metrics.json` also has, for each length, the share of examples whose gate closed and the mean loop where it closed (`gate_closed`).

`compare.png` has ten panels:

1. Accuracy by input length with `oracle` stopping. Grey band = training lengths, dashed line = the paper's test length.
2. The same with `batch_confidence` stopping, the paper's rule without an oracle.
3. The same with `example_confidence` stopping.
4. The same with `converged` stopping: does the state of the answer show that the model has finished?
5. The same with `gate_closed` stopping: does the model's gate say that it has finished, and is the answer right then? A gate that never closes counts as wrong.
6. At the longest training length: accuracy after each loop. Does the model reach the answer at loop T(n), and does it keep it in the loops after?
7. At the paper's test length: accuracy after each loop.
8. Same length: relative size of the state update after each loop (log axis). `converged` stopping reads an example at its first loop below the dash-dotted line (`converge_eps`); panel 8 shows the mean over the examples, the rule decides for each example.
9. Same length: mean gate value in each loop. `gate_closed` stopping reads an example at its first loop below the dash-dotted line (0.5); again the panel shows the mean and the rule decides for each example.
10. Training loss by step (log axis; a loss below 1e-7 is drawn at 1e-7). For a run with `KEEP`, a circle marks the step whose model the run ended with: panels 1 to 9 show that model.

Panel 6 has its own loop axis, because a shorter input runs fewer loops. Panels 7 to 9 share one. The dotted line marks T(n). Panel 6 is empty if the runs did not evaluate the longest training length, as in `make smoke`. A run that was evaluated before a stopping rule was added has no line in that rule's panel; its cells in `summary.csv` are empty.

`compare_all.png` has the same ten panels and puts the loss settings side by side. It has every run of the task with the same number of training steps: the runs with the paper's loss and the runs from the `hold_<H>`, `stop_<S>`, `ownstop_<K>`, `window_<W>` and `attention_nearest` folders. For example, `results/steps_30000/parity/compare_all.png` has the runs from `results/steps_30000/`, `results/steps_30000_hold_10/` and `results/steps_30000_stop_10/`. A line is a model with one loss setting, such as "state_only, hold 10". A run with `KEEP` is a line of its own, and its setting ends with "keep N". The color is the model and the line style is the loss setting (solid = the paper's loss). A model is a gate; a gate with an attention window or with nearest-match attention is a model of its own with its own color, such as "none, window 2" or "fixed_point, attention nearest". The figure is written only if at least two of these folders have a run, and it never mixes runs with different numbers of training steps. In panel 10 each line is the loss that the run was trained with. With `HOLD` or `STOP` this loss has more terms than the paper's loss, so compare its level only between runs with the same loss setting.

`training.png` is for looking at a training itself. It has one panel for each column of `train_log.csv`, all over the training step and one below the other, so that a jump in one column can be looked up in the others: the loss and its parts, how many gates closed and at which loop, the gradient norm, the learning rate and the curriculum. A line is one run, finished or not: the color is the gate and the line style is the seed. A row of the log is one training step, so the lines are noisy, and what happens between two rows is not in the log; only `grad_norm_max` covers every step. Logs written before a column existed have no line in its panel. Like the other figures it is written at the end of every run and by `make plots`.

A run without a `metrics.json` has not finished: it is still training, or it stopped before the end. Its training loss is a thin line in panel 10, and it is in no other panel and not in the summary. While no run of a task has finished, `compare.png` is the training loss alone.

`summary.png` is a heatmap with tasks as rows and gates as columns. Each cell is the accuracy at the paper's test length with `example_confidence` stopping. `summary.csv` has all five stopping rules as mean and std over seeds; `make run-all` prints it at the end.

## Adding a gate

1. Create `looped/gates/<name>.py`. The file name is the gate's name on the command line.
2. Define one class that subclasses `Gate`.
3. In `forward`, return z with values in [0, 1] and shape (B, T, d) or (B, T, 1), or `None` for no gate.
4. Initialize the bias of the gate's final linear layer to `GATE_BIAS_INIT`, so the model starts close to the ungated one.
5. Run `make smoke`.
6. Run `make run-gate GATE=<name>`.

A complete example, `looped/gates/proposal_only.py`:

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

Rules:

- One gate per file.
- The file name is the gate's name.
- The class subclasses `Gate`.
- A gate only computes z. It never changes the update rule, and `model.py`, `train.py` and `evaluate.py` stay untouched.
- A gate that is meant to say "finished" returns a value below 0.5 on the answer positions once the model has finished. The stopping rule `gate_closed` then reads the answer there.

The gate `stop` differs from the others in two ways: it returns one value per row, shape (B, T, 1), and it starts more open than `GATE_BIAS_INIT` (z about 0.996), because it is trained with `STOP=` to stay open until the answer is there.

The gate `fixed_point` differs too: it has no weights, and it gives all rows of a sequence the same value. It is named after what it detects: a fixed point of the block, a state that the block no longer changes. In each loop it measures how far the block wants to move each row, `|proposal - h_prev| / |h_prev|`, and takes the largest value of the sequence. Above 0.1 the gate is open (z about 1). Below it the gate is closed (z about 0) and the whole state is frozen. It looks at all rows because a single row can stand still while a change is still on its way from other rows; when no row changes, nothing can change any more. The gate does not know the task, the input length or the loop number. It only helps a model whose state comes to rest when the answer is there, which so far means parity with `WINDOW=2` and `HOLD=10`. The rule is the fixed-point stop of Movahedi et al., "Fixed-Point Reasoners" ([arXiv 2606.18206](https://arxiv.org/abs/2606.18206)), who stop a looped transformer when the largest relative change of its state is below 0.1. With `OWNSTOP=` the loss is read where this gate closes.

The gate `fixed_point_at_test` is the gate `fixed_point` switched on only after training. During training it does nothing, as the gate `none`: nothing freezes the state, so the block has to come to rest by itself, and the gate never reports "closed". In the evaluation it is the gate `fixed_point`. With `OWNSTOP=K` this gives a training with a fixed number of loops: no gate closes during training, so every example is read at loop K, and after training the gate shows where the model stops by itself. `make run-gate GATE=fixed_point_at_test OWNSTOP=30 WINDOW=2` and the same command with `GATE=fixed_point` differ in one thing: whether the gate already acts, and decides where the loss is read, during training.

Nothing has to be registered: `make list-gates` shows the new gate as soon as the file exists.

## Adding a task

1. Create `looped/tasks/<name>.py` with `VOCAB_SIZE`, `EMBEDDING` (`"onehot_linear"` or `"table"`) and `make_batch(batch_size, min_digits, max_digits) -> Batch`. `max_digits` is inclusive.
2. Register it in `TASKS` in `looped/tasks/__init__.py`.
3. Add `configs/<name>.yaml`; copy an existing config and adjust it.

A task that is not in the paper goes in `looped/tasks/extras/<name>.py` and is registered in `EXTRA_TASKS` in `looped/tasks/extras/__init__.py`; the rest is the same. `TASKS` then has it, and `all` on the command line still means the paper's six tasks.

## Extra tasks

The tasks in `looped/tasks/extras/` are not in the paper. They are run by name, for example `TASK=cups`.

**`cups` is a cup game.** A ball lies under the left one of three cups. Every row of the input is one token: `A` swaps the left and the middle cup, `B` swaps the middle and the right cup, and `x` is a junk row that does nothing. The answer is one token at `=`: where the ball is at the end (left, middle or right).

```
A x B x x A =       answer: right
```

Half of the rows are junk, as half of the rows of a parity input are zeros. Unlike in parity, the order of the rows matters: `A B` ends right and `B A` ends in the middle, so the number of moves does not give the answer.

**`cups_switch` is the cup game with a switch.** It has two more tokens: after `off` the moves do not count, and after `on` they count again. Before the first of the two, the moves count. A move that does not count is the same token as one that counts, so a row does not show by itself whether it counts: that depends on the nearest `off` or `on` before it.

```
A off B A on B =    answer: right (if all four moves counted: middle)
```

A fifth of the rows are `off` or `on`, a fifth are junk and the rest are moves. `off` and `on` are drawn alike, whatever the switch is at, so `off off` occurs. Measured on 5,000 inputs of 20 rows: 62% of the moves count, and for 52% of the inputs the answer is another one if the switch is ignored.

Both tasks use parity's settings (`configs/cups.yaml`, `configs/cups_switch.yaml`): the length is the number of rows before `=`, 1 to 20 in training and 1 to 60 in the evaluation, and T(n) = n. A model that always gives the same answer is right for about a third of the inputs (38% at 20 rows of `cups_switch`). The two tasks have one vocabulary, so a model of one can read the inputs of the other. Example: `make run-gate TASK=cups GATE=fixed_point OWNSTOP=40 LOOPCOST=0.02 ATTENTION=nearest`.

## wandb

Every run logs to the wandb project `looped-tf-gates` under the name `<task>/<gate>/seed<k>`: loss, learning rate, current max digits, the gradient norm and the largest gradient norm of the last 100 steps, every 100 steps, and at the end the accuracy under the five stopping rules and `compare.png`. A run with `KEEP` also logs the accuracy of every check.

- Log in once: `uv run --extra cpu wandb login` (or `--extra cu130`).
- Another project or team: set `WANDB_PROJECT` or `WANDB_ENTITY`.
- No logging: `WANDB_MODE=disabled make run-gate ...`. Log to disk only: `WANDB_MODE=offline`.
- `make smoke` never logs to wandb.

## Running on the cluster

Run locally first. The cluster targets are an optional path to the ETH D-INFK student cluster; they use ssh, so you don't log in by hand. The code reaches the cluster only through git: push locally, the cluster pulls. The cluster runs the branch you are on, at its last pushed commit.

One-time setup:

1. Connect to the ETH VPN and make sure `ssh <login>@student-cluster.inf.ethz.ch` works without a password. If it asks for one, install your ssh key once with `ssh-copy-id <login>@student-cluster.inf.ethz.ch`.
2. `cp cluster/config.example.env cluster/config.env` and fill it in. Git ignores `cluster/config.env`.
3. `make cluster-setup`. It clones this repo into `CLUSTER_DIR`, installs uv if it is missing and creates the environment.
4. Optional, for wandb: log in to the cluster once, `cd` into `CLUSTER_DIR` and run `uv run --extra cu130 wandb login`. Without it, jobs log offline; upload those runs later with `uv run --extra cu130 wandb sync wandb/offline-*`.

Every time:

| target | what it does |
|---|---|
| `git push` | the cluster only sees pushed commits |
| `make cluster-run TASK=<task> [GATE= SEEDS=1 STEPS= HOLD= STOP= OWNSTOP= LOOPCOST= WRONGSTOP= WINDOW= ATTENTION= KEEP= SKIP_DONE= TIME=04:00:00]` | switch the cluster to your branch and its last pushed commit, then queue one job that trains one task: the gate in `GATE`, or without `GATE` every gate one after another. It refuses to start without `TASK`, while you have unpushed commits, while the `Makefile` or `cluster/` has uncommitted changes (the cluster's job script would not know your new options), or while one of your jobs still runs or waits on other code |
| `make cluster-status` | the queue (`squeue`) and the last lines of the newest job log |
| `make cluster-fetch` | copy the cluster's `results/` into the local `results/` and rebuild the figures. While a job is running, this shows the training loss of the run in progress |

Examples:

- `make cluster-run TASK=parity GATE=state_only`: one gate on parity, about 2 hours, inside the default limit of 4 hours.
- `make cluster-run TASK=parity GATE=none STEPS=30000`: a shortened run. It is written to `results/steps_30000/`.
- `make cluster-run TASK=parity GATE=state_only STEPS=30000 HOLD=10`: a shortened run that is also trained to keep its answer for 10 loops. It is written to `results/steps_30000_hold_10/`.
- `make cluster-run TASK=parity GATE=stop STEPS=30000 STOP=10`: a shortened run of the stop gate with the stop loss. It is written to `results/steps_30000_stop_10/`.
- `make cluster-run TASK=parity GATE=none STEPS=30000 HOLD=10 WINDOW=2`: a shortened run without a gate, with the attention window and the hold loss. It is written to `results/steps_30000_hold_10_window_2/`.
- `make cluster-run TASK=parity GATE=fixed_point STEPS=30000 HOLD=10 WINDOW=2`: the same with the gate `fixed_point`, which closes when the whole state has come to rest. It is written to the same folder, next to the run without a gate.
- `make cluster-run TASK=parity GATE=fixed_point STEPS=30000 OWNSTOP=40 LOOPCOST=0.02 WINDOW=2 KEEP=1000`: the gate `fixed_point` trained without the loop count and with a loop cost. The model is saved and checked every 1,000 steps, and the run ends with the best checked model. It is written to `results/steps_30000_ownstop_40_loopcost_0.02_window_2_keep_1000/`.
- `make cluster-run TASK=parity GATE=fixed_point STEPS=30000 OWNSTOP=40 LOOPCOST=0.02 WRONGSTOP=1 ATTENTION=nearest KEEP=1000`: the same training with the cost of a wrong stop and with nearest-match attention in place of the window. It is written to `results/steps_30000_ownstop_40_loopcost_0.02_wrongstop_1_attention_nearest_keep_1000/`.
- `make cluster-run TASK=parity TIME=12:00:00 SKIP_DONE=1`: every gate on parity, about 9 hours with the five gates in the repo. With `SKIP_DONE=1`, gates that already have a finished run are not trained again.
- `make cluster-run TASK=parity PARALLEL_TEST=1 TIME=00:15:00`: a measurement, not a training run. The job times the training loop with 1, 2 and 3 runs at once on the GPU (`cluster/parallel_test.py`) and writes a table to the job log: steps per second of all runs together, GPU load and GPU memory. It takes a few minutes and writes nothing to `results/`. `make cluster-status` shows the table when the job has finished.

**`TASK` is required and names exactly one task** (`parity`, `copy`, `addition`, `binary_sum`, `multiplication` or `unique_set`, or an extra task: `cups` or `cups_switch`), so that nobody spends GPU hours on every task by accident. There is no `TASK=all` on the cluster: to train several tasks, queue one job per task.

Set `TIME` from the table below, plus some margin.

How long it takes on one RTX 5060 Ti, measured with the gate `none` (the other gates take up to about 15% longer):

| task | hours per run (100001 steps) |
|---|---|
| parity | 1.7 |
| copy | 2.2 |
| binary_sum | 2.3 |
| unique_set | 2.9 |
| addition | 3.2 |
| multiplication | 4.7 |

One gate on all six tasks takes about 17 hours, in six jobs; every gate on every task with one seed takes about 4 days. Training needs up to 5 GiB of GPU memory.

Things to know:

- **GPU:** set `CLUSTER_GPU` to `5060ti` or `2080ti`. The CUDA 13 build does not run on the GTX 1080 Ti, and `make cluster-run` refuses it.
- **Login nodes** are for setup only. Never train there.
- **Branches:** the cluster has one copy of the repo per person, and `make cluster-run` switches it to the branch you are on. A job reads gates and configs while it runs, so while one of your jobs runs or waits, `make cluster-run` queues more jobs only on the same commit. For other code, wait until those jobs are done, or cancel them on the cluster with `scancel <job id>`. Do not change files in the cluster's copy: change them locally, commit and push.
- **Limits per user:** 1 running job and 2 queued, 1 GPU, 24 GiB RAM. This is why one job runs several configs in a row.
- **Time:** a job is killed at `TIME`. The default is 4 hours; the cluster's maximum is 7 days. A job ends as soon as its runs are done, but a job that hangs uses GPU hours until the limit, so do not set `TIME` far above what the job needs. A single run cannot be resumed: if the job is killed, the run in progress is lost. Finished runs are kept, and `SKIP_DONE=1` continues with the rest.
- **Storage:** the home directory has only 20 GiB, so the repo, the environment and the results live under `/scratch/users/<login>` (100 GiB, not backed up).
- **Fetch regularly:** access and data are deleted when the course ends. `make cluster-fetch` is the only copy you keep.

## Reproduction reference

`make reproduce` trains the gate `none` on parity with the paper's settings and prints its accuracy at the test length next to the paper's reference (near 100%); `make reproduce TASKS=all` does this for all six tasks.

What this README and the figures call "the paper's test length" is `paper_test_length` in `configs/<task>.yaml`. It is the test length of the code that Fan et al. released (`test_len` in their config files). The paper itself names one test length per task in its Figure 5, and for copy, multiplication and unique_set that length is longer:

| task | test length used here (released code) | test length in the paper's Figure 5 | training lengths |
|---|---|---|---|
| parity | 40 | 40 | 1 to 20 |
| copy | 30 | 35 | 1 to 19 |
| addition | 30 | 30 | 1 to 19 |
| binary_sum | 24 | 24 | 1 to 19 |
| multiplication | 15 | 16 | 1 to 11 |
| unique_set | 30 | 35 | 1 to 19 |

At its Figure 5 lengths the paper reports an accuracy of about 1 for the loop that its confidence rule picks (our `batch_confidence`). Its Figure 4 shows the accuracy over a range of test lengths with oracle stopping; the text does not say where that range ends. Every run here also evaluates a range (`eval.lengths` in the config), which includes both lengths of the table, so panels 1 to 4 of `compare.png` and `metrics.json` have the accuracy at the Figure 5 length too. The dashed line, panels 6 to 8 and the summary use `paper_test_length`; change that one line in a task's config to use the Figure 5 length instead.

For multiplication, the length is that of the second operand; the first has 1 or 2 digits in training and 2 at test. The paper reports that EMA helps on parity and binary_sum; it is off in the configs, as in the original ones (`ema: true` turns it on).

The original code is kept under the git tag `fan-original`. It called three tasks differently: `sum_reverse` is now `binary_sum`, `multi` is `multiplication`, `dict` is `unique_set`.
