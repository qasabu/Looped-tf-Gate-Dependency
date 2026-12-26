"""Several runs in a row: list the gates, pick a gate from a menu, run everything.

The Makefile calls this file. Every menu choice can also be given as an option, so a coding
agent never needs the menu:

    python -m looped.cli list-gates
    python -m looped.cli run-gate [--gate G] [--tasks parity] [--seeds 1] [--steps N] [--hold H] [--stop S] [--ownstop K] [--loopcost C] [--wrongstop C] [--window W] [--attention nearest] [--keep N] [--smoke] [--skip-done]
    python -m looped.cli run-all  [--tasks parity] [--seeds 1] [--steps N] [--hold H] [--stop S] [--ownstop K] [--loopcost C] [--wrongstop C] [--window W] [--attention nearest] [--keep N] [--smoke] [--skip-done]
    python -m looped.cli reproduce [--tasks parity] [--seeds 1] [--skip-done]
    python -m looped.cli env

Without --tasks, every command runs parity only. Other tasks must be asked for by name, or
all six with --tasks all, so that nobody spends GPU hours on them by accident. "all" means the
paper's six tasks: an extra task (looped/tasks/extras/) always has to be named.
"""

import argparse

import torch

from looped import plots
from looped.gates import available_gates
from looped.run import ATTENTIONS, gate_acts_in_training, results_root, run
from looped.tasks import PAPER_TASKS, TASKS
from looped.train import pick_device

PAPER_REFERENCE = "near 100%"  # Fan et al. report near-perfect accuracy at their test lengths on all six tasks
DEFAULT_TASK = "parity"         # what runs when no task is given


def parse_names(value: str, available: list, what: str, everything: list | None = None) -> list:
    """'all' or a comma-separated list of names, checked against the available ones. 'all' means
    `everything` if it is given: for tasks, the paper's six and not the extra tasks."""
    if value == "all":
        return list(everything or available)
    names = [name.strip() for name in value.split(",") if name.strip()]
    for name in names:
        if name not in available:
            raise SystemExit(f"Unknown {what} '{name}'. Available: {', '.join(available)}")
    return names


def choose(what: str, options: list, default: str | None = None) -> list:
    """Numbered menu on the terminal. Returns the chosen option as a list of one. With a
    default, pressing Enter chooses it."""
    print(f"\nChoose a {what}:")
    for number, option in enumerate(options, start=1):
        print(f"  {number}  {option}")
    prompt = f"Number (Enter = {default}): " if default else "Number: "
    while True:
        answer = input(prompt).strip()
        if answer == "" and default:
            return [default]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return [options[int(answer) - 1]]
        print(f"Please type a number from 1 to {len(options)}.")


def run_many(tasks: list, gates: list, n_seeds: int, steps, smoke: bool, skip_done: bool = False, hold=None,
             stop=None, window=None, ownstop=None, loopcost=None, keep=None, wrongstop=None, attention=None) -> list:
    """Every gate x every task x every seed, one after another. Returns the summary rows.
    With skip_done, a run whose folder already has a metrics.json is not repeated; this
    continues an interrupted sweep. With stop, the gate 'none' is left out when other gates
    are asked for too: it has no gate that the stop loss could train. With loopcost or wrongstop,
    the gates that give no values during training are left out in the same way."""
    if stop and len(gates) > 1 and "none" in gates:
        print("--stop: leaving out the gate 'none', which has no gate to train")
        gates = [gate for gate in gates if gate != "none"]
    idle = [gate for gate in gates if (loopcost or wrongstop) and not gate_acts_in_training(gate)]
    if idle and len(gates) > 1:  # both costs work through the gate values
        options = " and ".join(name for name, value in (("--loopcost", loopcost), ("--wrongstop", wrongstop)) if value)
        print(f"{options}: leaving out {', '.join(idle)}, which give no gate values during training")
        gates = [gate for gate in gates if gate not in idle]
    root = results_root(smoke, steps, hold, stop, window, ownstop, loopcost, keep, wrongstop, attention)
    total = len(tasks) * len(gates) * n_seeds
    print(f"{total} run(s): tasks {', '.join(tasks)} | gates {', '.join(gates)} | seeds 0..{n_seeds - 1}")
    for task in tasks:
        for gate in gates:
            for seed in range(n_seeds):
                finished = (root / task / gate / f"seed{seed}" / "metrics.json").exists()
                if skip_done and finished:
                    print(f"skip {task} / {gate} / seed {seed}: already finished", flush=True)
                    continue
                run(task, gate, seed, steps, smoke, hold, stop, window, ownstop, loopcost, keep, wrongstop, attention)
    return plots.plot_summary(root)


def print_environment():
    """Which torch build is installed and which device training will use."""
    device = pick_device()
    name = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"torch {torch.__version__}, device: {device}{name}")
    if "+cu" in torch.__version__ and device.type != "cuda":
        print("The CUDA build is installed but no GPU is usable. `nvidia-smi` must report CUDA "
              "13.0 or higher; otherwise update the NVIDIA driver or run `make setup TORCH=cpu`.")


def main():
    parser = argparse.ArgumentParser(description="Run several gate experiments in a row.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-gates", help="print the gates found in looped/gates/")
    commands.add_parser("env", help="print the torch build and the device")
    for name in ("run-gate", "run-all", "reproduce"):
        command = commands.add_parser(name)
        command.add_argument("--seeds", type=int, default=1, help="number of seeds: runs seeds 0 .. N-1")
        command.add_argument("--skip-done", action="store_true", help="do not repeat runs that already finished")
        command.add_argument("--tasks", default=None,
                             help=f"a comma-separated list of tasks, or 'all' for the paper's six (default: {DEFAULT_TASK})")
        if name != "reproduce":  # reproduce always uses exactly the paper's settings
            command.add_argument("--steps", type=int, default=None)
            command.add_argument("--hold", type=int, default=None,
                                 help="not in the paper: also train on this many loops after the task's own loop")
            command.add_argument("--stop", type=int, default=None,
                                 help="not in the paper: also train the gate to close after the task's own loop, "
                                      "running this many more loops")
            command.add_argument("--ownstop", type=int, default=None,
                                 help="not in the paper: train without the task's loop count. Every step runs "
                                      "this many loops and each example is read where its own gate closes")
            command.add_argument("--loopcost", type=float, default=None,
                                 help="not in the paper, with --ownstop: every loop before the model's own stop "
                                      "costs a little. The value is what the loss adds for an example that "
                                      "uses all the loops")
            command.add_argument("--wrongstop", type=float, default=None,
                                 help="not in the paper, with --ownstop: a closed gate costs while the answer "
                                      "is wrong. The value is the weight of that cost in the loss")
            command.add_argument("--window", type=int, default=None,
                                 help="not in the paper: attention reaches only the row itself and the "
                                      "rows right before it, this many rows in all")
            command.add_argument("--attention", choices=ATTENTIONS, default=None,
                                 help="not in the paper: with 'nearest' a row reads the nearest row before it "
                                      "that matches, in place of all rows before it. Not together with --window")
            command.add_argument("--keep", type=int, default=None,
                                 help="not in the paper: save and check the model after every this many steps, "
                                      "and end with the best checked model in place of the last one")
            command.add_argument("--smoke", action="store_true")
        if name == "run-gate":
            command.add_argument("--gate", default=None, help="without it, a menu asks")
    args = parser.parse_args()
    gates, tasks, paper_tasks = available_gates(), list(TASKS), list(PAPER_TASKS)

    if args.command == "list-gates":
        print("\n".join(gates))

    elif args.command == "env":
        print_environment()

    elif args.command == "run-gate":
        interactive = args.gate is None  # then a menu asks for the gate, and for the task if it is not given
        chosen_gates = choose("gate", gates) if interactive else parse_names(args.gate, gates, "gate")
        if args.tasks is not None:
            chosen_tasks = parse_names(args.tasks, tasks, "task", paper_tasks)
        else:
            chosen_tasks = choose("task", tasks, default=DEFAULT_TASK) if interactive else [DEFAULT_TASK]
        plots.print_summary(run_many(chosen_tasks, chosen_gates, args.seeds, args.steps, args.smoke, args.skip_done,
                                     args.hold, args.stop, args.window, args.ownstop, args.loopcost, args.keep,
                                     args.wrongstop, args.attention))

    elif args.command == "run-all":
        chosen_tasks = parse_names(args.tasks or DEFAULT_TASK, tasks, "task", paper_tasks)
        plots.print_summary(run_many(chosen_tasks, gates, args.seeds, args.steps, args.smoke, args.skip_done,
                                     args.hold, args.stop, args.window, args.ownstop, args.loopcost, args.keep,
                                     args.wrongstop, args.attention))

    elif args.command == "reproduce":
        chosen_tasks = parse_names(args.tasks or DEFAULT_TASK, tasks, "task", paper_tasks)
        rows = run_many(chosen_tasks, ["none"], args.seeds, steps=None, smoke=False, skip_done=args.skip_done)
        print("\nReproduction of Fan et al. (gate 'none'), exact-match accuracy at the paper's test length:")
        plots.print_summary([row for row in rows if row["gate"] == "none"], rules=["oracle", "batch_confidence"])
        print(f"Paper's reference, the same for all six tasks: {PAPER_REFERENCE}.")


if __name__ == "__main__":
    main()
