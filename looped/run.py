"""One run: train -> evaluate -> save -> refresh figures.

    uv run --extra cu130 python -m looped.run --task parity --gate state_only --seed 0 [--steps N] [--hold H] [--stop S] [--ownstop K] [--loopcost C] [--wrongstop C] [--window W] [--attention nearest] [--keep N] [--smoke]

The run folder results/<task>/<gate>/seed<k>/ gets config.yaml, train_log.csv, metrics.json
and model.pt. Running the same task, gate and seed again overwrites the folder. A run with
--steps N, --hold H, --stop S, --ownstop K, --loopcost C, --wrongstop C, --window W, --attention nearest
or --keep N goes to its own folder instead: results/steps_N/, results/hold_H/, results/stop_S/,
results/ownstop_K/, results/window_W/, results/attention_nearest/, results/keep_N/ or a combination such as
results/steps_N_stop_S/ or results/ownstop_K_loopcost_C_wrongstop_C/, each with the same layout. With --keep the run folder also
gets checks.csv and checkpoints/, and model.pt and metrics.json are those of the best checked
model (see train.py).
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
import wandb
import yaml

from looped import plots
from looped.evaluate import check_accuracy, evaluate
from looped.gates import available_gates, build_gate
from looped.model import LoopedTransformer
from looped.tasks import TASKS
from looped.train import max_digits_at, pick_device, set_seed, train

CONFIG_DIR = Path(__file__).parent.parent / "configs"
WANDB_PROJECT = "looped-tf-gates"  # override with the environment variable WANDB_PROJECT
ATTENTIONS = ["nearest"]  # the values of --attention; without it the block has the paper's attention (see block.py)


def longest_training_length(train_cfg: dict) -> int:
    """The longest input length the curriculum reaches: max_digits, or less in a short run."""
    return max_digits_at(train_cfg["steps"] - 1, train_cfg["curriculum_interval"], train_cfg["max_digits"])


def load_config(task: str, steps: int | None = None, smoke: bool = False, hold: int | None = None,
                stop: int | None = None, window: int | None = None, ownstop: int | None = None,
                loopcost: float | None = None, keep: int | None = None, wrongstop: float | None = None,
                attention: str | None = None) -> dict:
    """Read configs/<task>.yaml and apply the command-line overrides."""
    config = yaml.safe_load((CONFIG_DIR / f"{task}.yaml").read_text())
    if steps is not None:
        config["train"]["steps"] = steps
    # Not in the paper: also train on the `hold` loops after the task's own loop, and train the
    # gate to close after the task's own loop, running `stop` more loops (see train.py). Both
    # are options of the run and not lines in the config files, so that such a run always goes
    # to its own results folder.
    config["train"]["hold_loops"] = hold or 0
    config["train"]["stop_loops"] = stop or 0
    # Not in the paper either: train without the task's loop count. Every step runs `ownstop`
    # loops and each example is read where its own gate closes (see train.py).
    config["train"]["own_stop_loops"] = ownstop or 0
    # With ownstop only: every loop before the model's own stop costs a little. `loopcost` is what
    # the loss adds for an example that uses all `ownstop` loops (see train.py).
    config["train"]["loop_cost"] = loopcost or 0.0
    # With ownstop only: a closed gate costs while the answer is wrong. `wrongstop` is the weight of
    # that term in the loss (see wrong_stop in train.py).
    config["train"]["wrong_stop_cost"] = wrongstop or 0.0
    # Not in the paper either: save and check the model every `keep` steps, and end with the best
    # checked model in place of the last one (see train.py).
    config["train"]["keep_every"] = keep or 0
    if window:  # not in the paper either: attention reaches only the nearest rows (see block.py)
        config["model"]["window"] = window
    if attention:  # not in the paper either: a row reads the nearest row before it that matches (see block.py)
        config["model"]["attention"] = attention
    if smoke:  # a quick end-to-end test of the code, not a result
        config["train"]["steps"] = 50
        config["eval"].update(lengths=[1, 6], paper_test_length=6, n_samples=32)
    if ownstop:  # such a model may need more loops than T(n): the evaluation gives gate_closed more (see evaluate.py)
        config["eval"].update(own_stop_loops=ownstop, own_stop_train_digits=longest_training_length(config["train"]))
    return config


def results_root(smoke: bool = False, steps: int | None = None, hold: int | None = None,
                 stop: int | None = None, window: int | None = None, ownstop: int | None = None,
                 loopcost: float | None = None, keep: int | None = None, wrongstop: float | None = None,
                 attention: str | None = None) -> Path:
    """The folder that holds the runs and their figures. Runs with --steps, --hold, --stop,
    --ownstop, --loopcost, --wrongstop, --window, --attention or --keep have their own folder, so
    they never overwrite a run with the paper's training and never share compare.png with one."""
    if smoke:
        return Path("results_smoke")
    settings = {"steps": steps, "hold": hold, "stop": stop, "ownstop": ownstop,
                "loopcost": loopcost and f"{loopcost:g}", "wrongstop": wrongstop and f"{wrongstop:g}",  # 0.020 and 0.02 are one folder
                "window": window, "attention": attention, "keep": keep}
    variant = "_".join(f"{name}_{value}" for name, value in settings.items() if value)
    return Path("results") / variant if variant else Path("results")


def gate_acts_in_training(gate: str) -> bool:
    """False for a gate that returns no value during training (none, fixed_point_at_test)."""
    state = torch.zeros(1, 2, 8)  # any size will do: whether a gate acts does not depend on it
    return build_gate(gate, 8).train()(h_prev=state, proposal=state + 1, x_emb=state, step=0) is not None


def run(task: str, gate: str, seed: int, steps: int | None = None, smoke: bool = False,
        hold: int | None = None, stop: int | None = None, window: int | None = None,
        ownstop: int | None = None, loopcost: float | None = None, keep: int | None = None,
        wrongstop: float | None = None, attention: str | None = None) -> dict:
    """Train and evaluate one model. Returns the content of metrics.json."""
    if attention and window:
        raise SystemExit("--window and --attention are two ways to choose the rows that a row reads. Use one of them.")
    if stop and gate == "none":
        raise SystemExit("--stop trains a gate to close, and the gate 'none' has nothing to train. Choose another gate.")
    if ownstop and (hold or stop):
        raise SystemExit("--ownstop reads each example where its own gate closes. --hold and --stop use the "
                         "task's loop count, so they cannot be combined with it.")
    if loopcost and not ownstop:
        raise SystemExit("--loopcost is a cost on the loops before the model's own stop. It needs --ownstop.")
    if wrongstop and not ownstop:
        raise SystemExit("--wrongstop is a cost on a closed gate while the answer is wrong, for a model that is "
                         "read at its own stop. It needs --ownstop.")
    for option, value in (("--loopcost", loopcost), ("--wrongstop", wrongstop)):
        if value and not gate_acts_in_training(gate):
            raise SystemExit(f"{option} trains the model through its gate values, and the gate '{gate}' gives "
                             "none during training. Choose another gate.")
    config = load_config(task, steps, smoke, hold, stop, window, ownstop, loopcost, keep, wrongstop, attention)
    config["gate"], config["seed"] = gate, seed

    root = results_root(smoke, steps, hold, stop, window, ownstop, loopcost, keep, wrongstop, attention)
    run_dir = root / task / gate / f"seed{seed}"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    set_seed(seed)
    device = torch.device("cpu") if smoke else pick_device()
    task_module = TASKS[task]
    model = LoopedTransformer(task_module.VOCAB_SIZE, task_module.EMBEDDING, gate=gate, **config["model"]).to(device)
    print(f"\n=== {task} / {gate} / seed {seed}: {config['train']['steps']} steps on {device} -> {run_dir}", flush=True)

    # WANDB_MODE=disabled or offline works as usual; --smoke never logs to wandb.
    wandb.init(project=os.environ.get("WANDB_PROJECT", WANDB_PROJECT), name=f"{task}/{gate}/seed{seed}",
               group=task, config=config, mode="disabled" if smoke else None)

    def check(checked_model):
        """With --keep, train() asks this during the training: the accuracy at the training
        lengths, read where the training reads the answer."""
        return check_accuracy(checked_model, task, config["eval"], longest_training_length(config["train"]),
                              "gate_closed" if ownstop else "oracle", device)

    kept = train(model, task_module, config["train"], run_dir, device, check if keep else None)
    if kept:
        print(f"kept the model after step {kept['kept_step']} ({100 * kept['check_accuracy']:.1f}% at the training "
              f"lengths); after the last step it was {100 * kept['last_check_accuracy']:.1f}%")

    metrics = evaluate(model, task, config["eval"], config["train"]["max_digits"], device)
    metrics.update(task=task, gate=gate, seed=seed, **(kept or {}))
    (run_dir / "metrics.json").write_text(json.dumps(metrics))
    torch.save(model.state_dict(), run_dir / "model.pt")

    compare_png = plots.plot_task(root, task)
    plots.plot_training(root, task)
    plots.plot_task_all(root, task)  # written only if other loss settings have runs with these steps
    plots.plot_summary(root)

    test_length = metrics["paper_test_length"]
    at_test_length = {rule: plots.accuracy_at_test_length(metrics, rule) for rule in plots.STOPPING_RULES}
    print(f"accuracy at length {test_length}: " + ", ".join(f"{rule} {100 * value:.1f}%" for rule, value in at_test_length.items()))
    wandb.summary.update({f"test_accuracy/{rule}": value for rule, value in at_test_length.items()})
    wandb.log({"compare": wandb.Image(str(compare_png))})
    wandb.finish()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train, evaluate and plot one run.")
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--gate", required=True, choices=available_gates())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="override the config's number of training steps")
    parser.add_argument("--hold", type=int, default=None, help="also train on this many loops after the task's own loop")
    parser.add_argument("--stop", type=int, default=None,
                        help="also train the gate to close after the task's own loop, running this many more loops")
    parser.add_argument("--ownstop", type=int, default=None,
                        help="train without the task's loop count: run this many loops and read each example "
                             "where its own gate closes")
    parser.add_argument("--loopcost", type=float, default=None,
                        help="with --ownstop: what the loss adds for an example that uses all the loops")
    parser.add_argument("--wrongstop", type=float, default=None,
                        help="with --ownstop: the weight of the cost on a closed gate while the answer is wrong")
    parser.add_argument("--window", type=int, default=None,
                        help="attention reaches only the row itself and the rows right before it, this many rows in all")
    parser.add_argument("--attention", choices=ATTENTIONS, default=None,
                        help="nearest: a row reads the nearest row before it that matches, in place of all rows before it")
    parser.add_argument("--keep", type=int, default=None,
                        help="save and check the model after every this many steps, and end with the best "
                             "checked model in place of the last one")
    parser.add_argument("--smoke", action="store_true", help="50 steps on CPU, small evaluation, output in results_smoke/")
    args = parser.parse_args()
    run(args.task, args.gate, args.seed, args.steps, args.smoke, args.hold, args.stop, args.window, args.ownstop,
        args.loopcost, args.keep, args.wrongstop, args.attention)
