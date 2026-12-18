"""Several runs in a row. The Makefile and cluster/job.sh call this file:

    python -m looped.cli run-gate --gate G --tasks T [--seeds 1] [--steps N] [--smoke] [--skip-done]
    python -m looped.cli env

--gate and --tasks each take one name, a comma-separated list, or 'all'.
"""

import argparse

import torch

from looped import plots
from looped.gates import available_gates
from looped.run import results_root, run
from looped.tasks import TASKS
from looped.train import pick_device


def parse_names(value: str, available: list, what: str) -> list:
    """'all' or a comma-separated list of names, checked against the available ones."""
    if value == "all":
        return list(available)
    names = [name.strip() for name in value.split(",") if name.strip()]
    for name in names:
        if name not in available:
            raise SystemExit(f"Unknown {what} '{name}'. Available: {', '.join(available)}")
    return names


def run_many(tasks: list, gates: list, n_seeds: int, steps, smoke: bool, skip_done: bool = False) -> list:
    """Every gate x every task x every seed, one after another. Returns the summary rows.
    With skip_done, a run whose folder already has a metrics.json is not repeated; this
    continues an interrupted sweep."""
    total = len(tasks) * len(gates) * n_seeds
    print(f"{total} run(s): tasks {', '.join(tasks)} | gates {', '.join(gates)} | seeds 0..{n_seeds - 1}")
    for task in tasks:
        for gate in gates:
            for seed in range(n_seeds):
                finished = (results_root(smoke, steps) / task / gate / f"seed{seed}" / "metrics.json").exists()
                if skip_done and finished:
                    print(f"skip {task} / {gate} / seed {seed}: already finished", flush=True)
                    continue
                run(task, gate, seed, steps, smoke)
    return plots.plot_summary(results_root(smoke, steps))


def print_environment():
    """Which torch build is installed and which device training will use."""
    device = pick_device()
    name = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"torch {torch.__version__}, device: {device}{name}")
    if "+cu" in torch.__version__ and device.type != "cuda":
        print("The CUDA build is installed but no GPU is usable. `nvidia-smi` must report CUDA "
              "13.0 or higher; otherwise update the NVIDIA driver or run `make setup TORCH=cpu`.")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate gates on tasks, one run after another.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env", help="print the torch build and the device")
    command = commands.add_parser("run-gate", help="every chosen gate x task x seed")
    command.add_argument("--gate", required=True, help="a gate, a comma-separated list, or 'all'")
    command.add_argument("--tasks", required=True, help="a task, a comma-separated list, or 'all'")
    command.add_argument("--seeds", type=int, default=1, help="number of seeds: runs seeds 0 .. N-1")
    command.add_argument("--steps", type=int, default=None, help="override the config's number of training steps")
    command.add_argument("--smoke", action="store_true", help="50 steps on CPU, small evaluation, output in results_smoke/")
    command.add_argument("--skip-done", action="store_true", help="do not repeat runs that already finished")
    args = parser.parse_args()

    if args.command == "env":
        print_environment()
    else:
        gates = parse_names(args.gate, available_gates(), "gate")
        tasks = parse_names(args.tasks, list(TASKS), "task")
        plots.print_summary(run_many(tasks, gates, args.seeds, args.steps, args.smoke, args.skip_done))


if __name__ == "__main__":
    main()
