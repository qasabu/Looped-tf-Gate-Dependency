"""One run: train -> evaluate -> save -> refresh figures.

    uv run --extra cu130 python -m looped.run --task parity --gate state_only --seed 0 [--steps N] [--hold H] [--stop S] [--window W] [--smoke]

The run folder results/<task>/<gate>/seed<k>/ gets config.yaml, train_log.csv, metrics.json
and model.pt. Running the same task, gate and seed again overwrites the folder. A run with
--steps N, --hold H, --stop S or --window W goes to its own folder instead: results/steps_N/,
results/hold_H/, results/stop_S/, results/window_W/ or a combination such as
results/steps_N_stop_S/, each with the same layout.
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
from looped.evaluate import evaluate
from looped.gates import available_gates
from looped.model import LoopedTransformer
from looped.tasks import TASKS
from looped.train import pick_device, set_seed, train

CONFIG_DIR = Path(__file__).parent.parent / "configs"
WANDB_PROJECT = "looped-tf-gates"  # override with the environment variable WANDB_PROJECT


def load_config(task: str, steps: int | None = None, smoke: bool = False, hold: int | None = None,
                stop: int | None = None, window: int | str | None = None, progress: int | None = None) -> dict:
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
    # Not in the paper either: the progress loss (see progress_step in train.py) in place of the
    # loss at the task's own loop.
    config["train"]["progress_loops"] = progress or 0
    if window:  # not in the paper either: attention reaches only the nearest rows, or a learned
        #         window with window "learn<W>" (see block.py)
        config["model"]["window"] = window
    if smoke:  # a quick end-to-end test of the code, not a result
        config["train"]["steps"] = 50
        config["eval"].update(lengths=[1, 6], paper_test_length=6, n_samples=32)
    return config


def results_root(smoke: bool = False, steps: int | None = None, hold: int | None = None,
                 stop: int | None = None, window: int | str | None = None, progress: int | None = None) -> Path:
    """The folder that holds the runs and their figures. Runs with --steps, --hold, --stop or
    --window have their own folder, so they never overwrite a run with the paper's training and
    never share compare.png with one."""
    if smoke:
        return Path("results_smoke")
    settings = {"steps": steps, "hold": hold, "stop": stop, "progress": progress, "window": window}
    variant = "_".join(f"{name}_{value}" for name, value in settings.items() if value)
    return Path("results") / variant if variant else Path("results")


def run(task: str, gate: str, seed: int, steps: int | None = None, smoke: bool = False,
        hold: int | None = None, stop: int | None = None, window: int | str | None = None,
        progress: int | None = None) -> dict:
    """Train and evaluate one model. Returns the content of metrics.json."""
    if stop and gate == "none":
        raise SystemExit("--stop trains a gate to close, and the gate 'none' has nothing to train. Choose another gate.")
    if progress and (hold or stop):
        raise SystemExit("--progress replaces the loss at the task's own loop; it cannot be combined with --hold or --stop.")
    config = load_config(task, steps, smoke, hold, stop, window, progress)
    config["gate"], config["seed"] = gate, seed

    root = results_root(smoke, steps, hold, stop, window, progress)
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

    train(model, task_module, config["train"], run_dir, device)

    metrics = evaluate(model, task, config["eval"], config["train"]["max_digits"], device)
    metrics.update(task=task, gate=gate, seed=seed)
    learned_window = model.stack.learned_window()
    if learned_window is not None:  # window "learn<W>": the width and softness each head learned
        metrics["learned_window"] = learned_window
        for layer, heads in enumerate(learned_window):
            print(f"layer {layer} learned window widths: " + " ".join(f"{w:.1f}" for w in heads["width"])
                  + " | softness: " + " ".join(f"{s:.2f}" for s in heads["softness"]))
    (run_dir / "metrics.json").write_text(json.dumps(metrics))
    torch.save(model.state_dict(), run_dir / "model.pt")

    compare_png = plots.plot_task(root, task)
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
    parser.add_argument("--smoke", action="store_true", help="50 steps on CPU, small evaluation, output in results_smoke/")
    args = parser.parse_args()
    run(args.task, args.gate, args.seed, args.steps, args.smoke, args.hold, args.stop)
