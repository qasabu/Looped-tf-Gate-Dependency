"""All figures. They are rebuilt from the run folders under results/, so `make plots`
can recreate them at any time.

    results/<task>/compare.png       the gates on one task, ten panels
    results/<task>/compare_all.png   the same panels, with the runs of every loss setting
    results/<task>/training.png      the training logs of the task's runs, one panel for each column
    results/summary.png              tasks x gates heatmap at the paper's test length
    results/summary.csv              the same for all five stopping rules, mean and std over seeds

Lines are gates. A gate keeps its color in every figure. Up to SEED_LINES seeds of a gate are
one thin line each, so that seeds which disagree stay visible. With more seeds, the line is
the mean and the shaded band reaches from the lowest to the highest seed.

A run without a metrics.json has not finished. Only its training loss is drawn, and its log in
training.png.
Runs with --steps N, --hold H, --stop S, --ownstop K, --loopcost C, --wrongstop C, --window W, --attention nearest
or --keep N are in their own folder (results/steps_N/, results/hold_H/, results/stop_S/, results/ownstop_K/,
results/window_W/, results/attention_nearest/, results/keep_N/, or a combination such as results/steps_N_stop_S/),
which has the same figures. Their titles name the setting.

compare.png never mixes folders. compare_all.png does: it has all runs with the same number of
training steps, whatever their training setting (--hold, --stop, --ownstop, --loopcost, --wrongstop,
--keep) and their block's attention (--window, --attention).
It is written only if at least two folders have such runs, into the folder that has only the
number of steps in its name (results/ or results/steps_N/).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from looped.evaluate import GATE_CLOSED  # noqa: E402
from looped.tasks import TASKS  # noqa: E402

STOPPING_RULES = ["oracle", "batch_confidence", "example_confidence", "converged", "gate_closed"]
# The panels of compare.png that show accuracy by input length: (stopping rule, title).
LENGTH_PANELS = [
    ("oracle", "1  Accuracy by input length, oracle stopping"),
    ("batch_confidence", "2  Same, batch_confidence stopping (one loop per length)"),
    ("example_confidence", "3  Same, example_confidence stopping (one loop per example)"),
    ("converged", "4  Same, converged stopping (when the state stops changing)"),
    ("gate_closed", "5  Same, gate_closed stopping (wrong if the gate never closes)"),
]

# Colors: a categorical palette checked for color-blind safety, assigned in this fixed order.
GATE_COLORS = {
    "none": "#257de0",        # blue
    "state_only": "#f2a600",  # yellow
}
EXTRA_COLORS = ["#008a17", "#6a4ce2", "#ec4647"]  # green, violet, red: for gates added later
INK, INK_SECONDARY, GRID, AXIS, TRAIN_BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
HEATMAP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
LOSS_FLOOR = 1e-7  # the loss axis is logarithmic and cannot show zero: lower values are drawn here
VARIANT_PREFIXES = ("steps_", "hold_", "stop_", "ownstop_", "window_", "attention_", "keep_")  # folders of runs that differ from the configs
SEED_LINES = 5  # a gate with up to this many seeds is drawn as one line per seed, with more as mean and band
# compare_all.png: the line style is the loss setting. Solid = the paper's loss, then in this order.
# training.png: the columns of train_log.csv in the order of their panels, each with what it is
# and whether its axis is logarithmic. A column that is not listed here gets a panel at the end.
LOG_PANELS = {
    "loss": ("the loss of the step; with a stop loss or a cost, the sum of the parts", True),
    "answer_loss": ("the part of the loss that asks for the right answer", True),
    "stop_loss": ("the part of the loss that trains the gate to close after the task's own loop", True),
    "closed": ("share of the examples whose gate closed within the loops of the step", False),
    "stop_loop": ("loop in which the gates closed, mean over the examples (1 = the first loop)", False),
    "loops_used": ("loops before the gate closes, counted from the gate values, mean over the examples", False),
    "wrong_stop": ("how much the gates are closed while the answer is wrong (wrong_stop in train.py)", True),
    "grad_norm": ("gradient norm of the logged step, before clipping", True),
    "grad_norm_max": ("largest gradient norm of all steps since the row before", True),
    "lr": ("learning rate", False),
    "max_digits": ("longest input length of the step (the curriculum)", False),
}
SEED_LINESTYLES = ["-", "--", ":", "-."]  # training.png: the seeds of a gate, in this order
PAPER_LOSS = "paper's loss"
LOSS_LINESTYLES = ["--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]


# ---------------------------------------------------------------- reading the run folders

def read_whole_log(run_dir: Path) -> dict:
    """{column: values} for every column of the train_log.csv of one run."""
    with open(run_dir / "train_log.csv", newline="") as log_file:
        reader = csv.DictReader(log_file)
        rows = list(reader)
    return {column: np.array([float(row[column]) for row in rows]) for column in reader.fieldnames}


def read_train_log(run_dir: Path):
    """(steps, losses) from the train_log.csv of one run."""
    log = read_whole_log(run_dir)
    return log["step"], log["loss"]


def load_runs(task_dir: Path) -> dict:
    """{gate: [run, ...]} for all finished runs of one task. A run is its metrics.json plus
    the training log as run["train_steps"] and run["train_loss"], and the threshold of the
    converged stopping rule from its config.yaml as run["converge_eps"]."""
    runs = {}
    for metrics_file in sorted(task_dir.glob("*/seed*/metrics.json")):
        run = json.loads(metrics_file.read_text())
        run["train_steps"], run["train_loss"] = read_train_log(metrics_file.parent)
        run["converge_eps"] = yaml.safe_load((metrics_file.parent / "config.yaml").read_text())["eval"]["converge_eps"]
        runs.setdefault(metrics_file.parent.parent.name, []).append(run)
    return runs


def load_unfinished(task_dir: Path) -> dict:
    """{gate: [(steps, losses), ...]} for the runs of one task that have a training log but no
    metrics.json: they are still training, or they stopped before the end."""
    logs = {}
    for log_file in sorted(task_dir.glob("*/seed*/train_log.csv")):
        if not (log_file.parent / "metrics.json").exists():
            logs.setdefault(log_file.parent.parent.name, []).append(read_train_log(log_file.parent))
    return logs


def settings_of(results_root: Path) -> dict:
    """The training settings in a folder name: steps_30000_hold_10 -> {"steps": "30000",
    "hold": "10"}. Empty for results/, whose runs use the training of the configs."""
    if not results_root.name.startswith(VARIANT_PREFIXES):
        return {}
    words = results_root.name.split("_")
    return dict(zip(words[::2], words[1::2]))


def result_folders(results_root: Path) -> list:
    """results/ and each folder in it for another training setting. results_root is any of them."""
    top = results_root.parent if settings_of(results_root) else results_root
    return [top] + sorted(folder for folder in top.glob("*") if folder.is_dir() and settings_of(folder))


def model_name(gate: str, settings: dict) -> str:
    """The gate, or the gate with what differs in its block: "none, window 2" for an attention
    window, "none, attention nearest" for nearest-match attention. Both change the block, so
    compare_all.png draws such a run as a model of its own."""
    return ", ".join([gate] + [f"{key} {settings[key]}" for key in ("window", "attention") if key in settings])


def gate_styles(results_root: Path) -> dict:
    """{gate: (color, linestyle)} in plotting order, for every gate that has a run in any
    result folder: a gate has the same color in every figure. The gates in GATE_COLORS have
    fixed colors; other gates take the extra colors by sorted name. After them come the gates with
    another block (an attention window or nearest-match attention), under their model_name, for
    compare_all.png."""
    gates, other_block = set(), set()
    for folder in result_folders(results_root):
        for path in folder.glob("*/*/seed*/train_log.csv"):
            gates.add(path.parent.parent.name)
            other_block.add(model_name(path.parent.parent.name, settings_of(folder)))
    styles = {gate: (color, "-") for gate, color in GATE_COLORS.items() if gate in gates}
    for i, name in enumerate(sorted(gates - set(GATE_COLORS)) + sorted(other_block - gates)):
        # After the extra colors are used up, they repeat with a dashed line.
        styles[name] = (EXTRA_COLORS[i % len(EXTRA_COLORS)], "-" if i < len(EXTRA_COLORS) else "--")
    return styles


def accuracy_at_test_length(run: dict, rule: str) -> float:
    return run["accuracy"][rule][run["lengths"].index(run["paper_test_length"])]


# ---------------------------------------------------------------- drawing helpers

def draw_seeds(ax, x, curves, color, linestyle):
    """The seeds of one gate. One seed is one line. Up to SEED_LINES seeds are one thin line each:
    two seeds that disagree have a mean that neither of them has. More seeds are their mean, with
    a band from the lowest to the highest seed."""
    n = min(len(curve) for curve in curves)  # seeds may differ in length if they ran with other settings
    y = np.array([curve[:n] for curve in curves], dtype=float)
    x = np.asarray(x[:n], dtype=float)
    marker = "o" if n == 1 else None
    if 1 < len(curves) <= SEED_LINES:
        for seed_curve in y:
            ax.plot(x, seed_curve, color=color, linestyle=linestyle, linewidth=1.3, marker=marker)
        return
    ax.plot(x, y.mean(axis=0), color=color, linestyle=linestyle, linewidth=2, marker=marker)
    if len(curves) > 1:
        ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=0.18, linewidth=0)


def seeds_note(runs: dict) -> str:
    """For the legend title: how the figure draws several seeds of a line (see draw_seeds).
    Empty if every line has one seed."""
    counts = [len(seeds) for seeds in runs.values()]
    few, many = any(1 < count <= SEED_LINES for count in counts), any(count > SEED_LINES for count in counts)
    if few and many:
        return f" (up to {SEED_LINES} seeds: one line per seed; more: mean, band = min to max)"
    if few:
        return " (one line per seed)"
    return " (line = mean over seeds, band = min to max)" if many else ""


def style_axis(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel(xlabel, fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, fontsize=9.5, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=INK_SECONDARY, labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def draw_loss(ax, runs, unfinished, styles, title):
    """The training-loss panel. The finished seeds of a line are drawn as in every panel.
    A run that has not finished is a thin line of its own. A circle marks the step whose model
    a run with --keep ended with: the other panels show that model, not the last one."""
    for name, (color, linestyle) in styles.items():
        if name in runs:
            losses = [np.maximum(run["train_loss"], LOSS_FLOOR) for run in runs[name]]
            draw_seeds(ax, runs[name][0]["train_steps"], losses, color, linestyle)
            for run, loss in zip(runs[name], losses):
                if run.get("kept_step") is not None:
                    ax.plot(run["kept_step"], np.interp(run["kept_step"], run["train_steps"], loss), marker="o",
                            markersize=7, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.6,
                            linestyle="none", zorder=3)
        for steps, loss in unfinished.get(name, []):
            ax.plot(steps, np.maximum(loss, LOSS_FLOOR), color=color, linestyle=linestyle, linewidth=1,
                    marker="o" if len(steps) == 1 else None)
    ax.set_yscale("log")
    style_axis(ax, title, xlabel="training step", ylabel=f"loss (drawn at {LOSS_FLOOR:g} if lower)")


def line_handles(runs, unfinished, styles) -> list:
    """Legend entries for the lines, with the number of finished and unfinished runs."""
    handles = []
    for name, (color, linestyle) in styles.items():
        counts = []
        if name in runs:
            counts.append(f"{len(runs[name])} seed{'s' if len(runs[name]) > 1 else ''}")
        if name in unfinished:
            counts.append(f"{len(unfinished[name])} unfinished")
        if counts:
            handles.append(Line2D([], [], color=color, linestyle=linestyle, linewidth=2,
                                  label=f"{name}  ({', '.join(counts)})"))
    return handles


def text_color_on(fill) -> str:
    """White or dark ink for text on a filled cell: whichever contrasts more with the fill."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in fill[:3])
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.2 else INK


# ---------------------------------------------------------------- one figure per task

def training_note(results_root: Path) -> str:
    """For the figure titles: what differs from the configs' training, read from the folder
    name (steps_30000_hold_10 -> ' (training: steps 30000, hold 10)'). Empty for results/."""
    settings = settings_of(results_root)
    return " (training: " + ", ".join(f"{key} {value}" for key, value in settings.items()) + ")" if settings else ""


def plot_task(results_root: Path, task: str):
    """Write results/<task>/compare.png from all runs of the task in this folder. Returns its
    path, or None if the task has no run."""
    runs, unfinished = load_runs(results_root / task), load_unfinished(results_root / task)
    if not runs and not unfinished:
        return None
    return draw_compare(results_root / task / "compare.png", task, training_note(results_root),
                        runs, unfinished, gate_styles(results_root))


def plot_training(results_root: Path, task: str):
    """Write results/<task>/training.png: the training logs of the task's runs in this folder,
    finished or not. One panel for each column of train_log.csv, all over the training step, so
    that a jump in one column can be looked up in the others. A line is one run: the color is
    the gate, the line style the seed. A row of a log is one training step (one batch), and
    train.py writes one every LOG_EVERY steps. Returns the path, or None if the task has no log."""
    logs = {}  # {(gate, seed): log}
    for log_file in (results_root / task).glob("*/seed*/train_log.csv"):
        logs[log_file.parent.parent.name, int(log_file.parent.name[len("seed"):])] = read_whole_log(log_file.parent)
    if not logs:
        return None
    found = {column for log in logs.values() for column in log} - {"step"}
    columns = [column for column in LOG_PANELS if column in found] + sorted(found - set(LOG_PANELS))
    styles = gate_styles(results_root)
    lines = []  # (gate, seed, color, linestyle), in the order of the legend
    for gate, (color, _) in styles.items():
        seeds = sorted(seed for run_gate, seed in logs if run_gate == gate)
        lines += [(gate, seed, color, SEED_LINESTYLES[i % len(SEED_LINESTYLES)]) for i, seed in enumerate(seeds)]

    legend_rows = -(-len(lines) // 3)
    height = 1.55 * len(columns) + 0.9 + 0.25 * legend_rows
    fig, axes = plt.subplots(len(columns), 1, figsize=(11, height), sharex=True, squeeze=False)
    for ax, column in zip(axes[:, 0], columns):
        what, logarithmic = LOG_PANELS.get(column, ("", False))
        for gate, seed, color, linestyle in lines:
            log = logs[gate, seed]
            if column in log:
                values = np.maximum(log[column], LOSS_FLOOR) if logarithmic else log[column]
                ax.plot(log["step"], values, color=color, linestyle=linestyle, linewidth=1.1,
                        marker="o" if len(values) == 1 else None)
        if logarithmic:
            ax.set_yscale("log")
        note = f" (drawn at {LOSS_FLOOR:g} if lower)" if logarithmic else ""
        style_axis(ax, f"{column}: {what}{note}" if what else column)
    axes[-1, 0].set_xlabel("training step", fontsize=9.5, color=INK_SECONDARY)
    handles = []
    for gate, seed, color, linestyle in lines:
        unfinished = "" if (results_root / task / gate / f"seed{seed}" / "metrics.json").exists() else ", unfinished"
        handles.append(Line2D([], [], color=color, linestyle=linestyle, linewidth=1.6, label=f"{gate}, seed {seed}{unfinished}"))
    top = 1 - (0.55 + 0.25 * legend_rows) / height
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.07, top), ncol=3, frameon=False, fontsize=9.5,
               labelcolor=INK)
    fig.suptitle(f"{task}: training logs{training_note(results_root)}", x=0.07, ha="left", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=top - 0.25 / height, bottom=0.6 / height, hspace=0.42)
    path = results_root / task / "training.png"
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def loss_setting(settings: dict) -> str:
    """The loss a folder's runs were trained with: "hold 10", "stop 10", "ownstop 30",
    "ownstop 30, loopcost 0.02", "ownstop 30, loopcost 0.02, wrongstop 1", or the paper's loss. A run that ended with its best checked
    model (--keep) says so here too ("ownstop 30, keep 1000"): it is a line of its own."""
    loss_keys = ("hold", "stop", "ownstop", "loopcost", "wrongstop", "keep")
    return ", ".join(f"{key} {value}" for key, value in settings.items() if key in loss_keys) or PAPER_LOSS


def plot_task_all(results_root: Path, task: str):
    """Write compare_all.png: the panels of compare.png with the task's runs from every folder
    that has the same number of training steps as results_root, whatever the loss setting and
    the block's attention. A line is a model with one loss setting: the color is the model (a
    gate, or a gate with a window or with nearest-match attention), the line style the loss
    setting. The figure goes to the folder that has only the steps in its name (results/ or
    results/steps_N/). Returns its path, or None if fewer than two folders have a run:
    compare.png shows all then."""
    steps = settings_of(results_root).get("steps")
    folders = result_folders(results_root)
    members = [folder for folder in folders if settings_of(folder).get("steps") == steps
               and any((folder / task).glob("*/seed*/train_log.csv"))]
    if len(members) < 2:
        return None
    losses = list(dict.fromkeys(loss_setting(settings_of(folder)) for folder in members))  # each once, in order
    others = [loss for loss in losses if loss != PAPER_LOSS]
    linestyles = {PAPER_LOSS: "-", **{loss: LOSS_LINESTYLES[i % len(LOSS_LINESTYLES)] for i, loss in enumerate(others)}}
    lines = []  # (model, loss setting, finished runs, unfinished logs)
    for folder in members:
        settings, finished, logs = settings_of(folder), load_runs(folder / task), load_unfinished(folder / task)
        for gate in set(finished) | set(logs):
            lines.append((model_name(gate, settings), loss_setting(settings), finished.get(gate), logs.get(gate)))
    colors = gate_styles(results_root)
    models = list(colors)
    lines.sort(key=lambda line: (models.index(line[0]), losses.index(line[1])))
    runs, unfinished, styles = {}, {}, {}
    for model, loss, finished, logs in lines:
        name = f"{model}, {loss}"
        styles[name] = (colors[model][0], linestyles[loss])
        if finished:
            runs[name] = finished
        if logs:
            unfinished[name] = logs
    base = folders[0] / f"steps_{steps}" if steps else folders[0]
    (base / task).mkdir(parents=True, exist_ok=True)
    return draw_compare(base / task / "compare_all.png", task, training_note(base), runs, unfinished, styles,
                        mixed_losses=True)


def draw_compare(path: Path, task: str, note: str, runs: dict, unfinished: dict, styles: dict, mixed_losses=False):
    """Draw the ten panels and write them to path. runs, unfinished and styles have one entry
    for each line of the figure: a gate, or with mixed_losses a model with its loss setting.
    While no run has finished, the figure is the training loss alone. Returns path."""
    if not runs:
        fig, ax_loss = plt.subplots(figsize=(8, 4.8))
        draw_loss(ax_loss, runs, unfinished, styles, "Training loss so far. The other panels need a finished run.")
        ax_loss.legend(handles=line_handles(runs, unfinished, styles), loc="upper right", frameon=False,
                       fontsize=10, labelcolor=INK)
        fig.suptitle(f"{task}: no finished run yet{note}", x=0.02, ha="left", fontsize=14, color=INK)
        fig.tight_layout()
        fig.savefig(path, dpi=130, facecolor="white")
        plt.close(fig)
        return path
    reference = next(iter(runs.values()))[0]
    test_length, max_train = reference["paper_test_length"], reference["max_train_digits"]
    oracle_loops = reference["oracle_loops"][reference["lengths"].index(test_length)]

    # Three columns: accuracy by length (panels 1 to 5), loop by loop (6 to 9), loss and legend.
    fig = plt.figure(figsize=(16, 12))
    columns = fig.add_gridspec(1, 3, wspace=0.2, left=0.05, right=0.98, top=0.91, bottom=0.06)
    left, middle, right = (columns[0, i].subgridspec(rows, 1, hspace=0.3)
                           for i, rows in enumerate([len(LENGTH_PANELS), 4, 2]))
    ax_oracle = fig.add_subplot(left[0])
    length_axes = [ax_oracle] + [fig.add_subplot(left[i], sharex=ax_oracle) for i in range(1, len(LENGTH_PANELS))]
    ax_train_accuracy = fig.add_subplot(middle[0])  # its own loop axis: a shorter input runs fewer loops
    ax_accuracy = fig.add_subplot(middle[1])
    ax_update = fig.add_subplot(middle[2], sharex=ax_accuracy)
    ax_gate = fig.add_subplot(middle[3], sharex=ax_accuracy)
    ax_loss = fig.add_subplot(right[0])
    ax_legend = fig.add_subplot(right[1])

    train_oracle_loops = None  # T(n) at the longest training length, if a run saved that curve
    rules_drawn = set()        # a run that was evaluated before a rule was added has no line for it
    for name, (color, linestyle) in styles.items():
        if name not in runs:
            continue
        seeds = runs[name]
        # Panels 1 to 5: accuracy against input length.
        for ax, (rule, _) in zip(length_axes, LENGTH_PANELS):
            accuracies = [run["accuracy"][rule] for run in seeds if rule in run["accuracy"]]
            if accuracies:
                draw_seeds(ax, seeds[0]["lengths"], accuracies, color, linestyle)
                rules_drawn.add(rule)
        # Panel 6: accuracy loop by loop at the longest training length.
        curves = [run["curves"][str(max_train)] for run in seeds if str(max_train) in run["curves"]]
        if curves:
            train_oracle_loops = curves[0]["oracle_loops"]
            loops = np.arange(1, len(curves[0]["accuracy"]) + 1)
            draw_seeds(ax_train_accuracy, loops, [c["accuracy"] for c in curves], color, linestyle)
        # Panels 7 to 9: what happens loop by loop at the paper's test length.
        curves = [run["curves"][str(test_length)] for run in seeds if str(test_length) in run["curves"]]
        if curves:
            loops = np.arange(1, len(curves[0]["accuracy"]) + 1)
            draw_seeds(ax_accuracy, loops, [c["accuracy"] for c in curves], color, linestyle)
            # The update of loop 1 is undefined (the state starts at zero), so it starts at loop 2.
            draw_seeds(ax_update, loops[1:], [c["update"][1:] for c in curves], color, linestyle)
            draw_seeds(ax_gate, loops, [c["gate"] for c in curves], color, linestyle)

    for ax, (rule, title) in zip(length_axes, LENGTH_PANELS):
        if rule not in rules_drawn:
            ax.text(0.5, 0.5, "these runs were evaluated before this rule was added", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9.5, color=INK_SECONDARY)
        ax.axvspan(1, max_train, color=TRAIN_BAND, zorder=0)
        ax.axvline(test_length, color=INK_SECONDARY, linestyle="--", linewidth=1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(reference["lengths"][0], reference["lengths"][-1])
        style_axis(ax, title, xlabel="input length" if ax is length_axes[-1] else None, ylabel="exact-match accuracy")

    if train_oracle_loops is None:  # the runs did not evaluate this length (as in `make smoke`)
        ax_train_accuracy.text(0.5, 0.5, f"input length {max_train} was not evaluated", ha="center", va="center",
                               transform=ax_train_accuracy.transAxes, fontsize=9.5, color=INK_SECONDARY)
        ax_train_accuracy.set_xticks([])
    else:
        ax_train_accuracy.axvline(train_oracle_loops, color=INK_SECONDARY, linestyle=":", linewidth=1.2)
    for ax in (ax_accuracy, ax_update, ax_gate):
        ax.axvline(oracle_loops, color=INK_SECONDARY, linestyle=":", linewidth=1.2)
    for ax in (ax_train_accuracy, ax_accuracy, ax_gate):
        ax.set_ylim(-0.03, 1.03)
    ax_update.set_yscale("log")
    # Converged stopping reads an example at its first loop below this line (panel 4 is the result).
    ax_update.axhline(reference["converge_eps"], color=INK_SECONDARY, linestyle="-.", linewidth=1)
    # gate_closed stopping reads an example at its first loop below this line (panel 5 is the result).
    ax_gate.axhline(GATE_CLOSED, color=INK_SECONDARY, linestyle="-.", linewidth=1)
    style_axis(ax_train_accuracy, f"6  Accuracy after each loop, input length {max_train} (longest in training)",
               ylabel="accuracy")
    style_axis(ax_accuracy, f"7  Same, input length {test_length} (paper's test length)", ylabel="accuracy")
    style_axis(ax_update, f"8  Relative update size |h_new - h| / |h|, input length {test_length}", ylabel="update")
    style_axis(ax_gate, f"9  Mean gate value in each loop, input length {test_length}", xlabel="loop", ylabel="gate z")
    for ax in (*length_axes[:-1], ax_accuracy, ax_update):  # the panel below shows the shared x-axis
        ax.tick_params(labelbottom=False)
    fig.align_ylabels([ax_train_accuracy, ax_accuracy, ax_update, ax_gate])

    # With HOLD or STOP a run's loss has more terms than the paper's loss, so the levels differ.
    draw_loss(ax_loss, runs, unfinished, styles,
              "10  Training loss (each line: the loss it was trained with)" if mixed_losses else "10  Training loss")

    # One legend for the whole figure, in the free cell at the bottom right.
    ax_legend.axis("off")
    oracle_label = "T(n): the loop where oracle stopping reads\n"
    if train_oracle_loops is None:
        oracle_label += f"({oracle_loops} in panels 7 to 9)"
    else:
        oracle_label += f"({train_oracle_loops} in panel 6, {oracle_loops} in panels 7 to 9)"
    handles = line_handles(runs, unfinished, styles) + [
        Patch(color=TRAIN_BAND, label=f"training lengths (1 to {max_train})"),
        Line2D([], [], color=INK_SECONDARY, linestyle="--", linewidth=1, label=f"paper's test length ({test_length})"),
        Line2D([], [], color=INK_SECONDARY, linestyle=":", linewidth=1.2, label=oracle_label),
        Line2D([], [], color=INK_SECONDARY, linestyle="-.", linewidth=1,
               label=f"below this line a stopping rule reads: converged at\nupdate {reference['converge_eps']:g} (panel 8), "
                     f"gate_closed at gate {GATE_CLOSED:g} (panel 9)"),
    ]
    if unfinished:
        handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=1, label="thin line in panel 10: an unfinished run"))
    if any(run.get("kept_step") is not None for seeds in runs.values() for run in seeds):
        handles.append(Line2D([], [], color=INK_SECONDARY, marker="o", markersize=7, markerfacecolor="white",
                              markeredgewidth=1.6, linestyle="none",
                              label="circle in panel 10: the step whose model a run with\nKEEP ended with "
                                    "(panels 1 to 9 show that model)"))
    lines = "Model, loss setting" if mixed_losses else "Gates"
    ax_legend.legend(handles=handles, loc="upper left", frameon=False, fontsize=10, labelcolor=INK,
                     title=f"{lines}{seeds_note(runs)}", title_fontsize=10, alignment="left")

    compared = "models and loss settings" if mixed_losses else "gates"
    fig.suptitle(f"{task}: {compared} compared{note}", x=0.05, ha="left", fontsize=14, color=INK)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- summary over all tasks

def summary_rows(results_root: Path) -> list:
    """One row per task and gate: accuracy at the paper's test length under every stopping rule,
    mean and std over seeds."""
    rows = []
    for task in TASKS:
        runs = load_runs(results_root / task)
        for gate in gate_styles(results_root):
            if gate not in runs:
                continue
            seeds = runs[gate]
            row = {"task": task, "gate": gate, "n_seeds": len(seeds), "test_length": seeds[0]["paper_test_length"]}
            for rule in STOPPING_RULES:  # NaN if every seed was evaluated before the rule was added
                values = [accuracy_at_test_length(run, rule) for run in seeds if rule in run["accuracy"]]
                row[f"{rule}_mean"] = float(np.mean(values)) if values else float("nan")
                row[f"{rule}_std"] = float(np.std(values)) if values else float("nan")
            rows.append(row)
    return rows


def plot_summary(results_root: Path):
    """Write results/summary.csv and results/summary.png. Returns the rows of the csv."""
    rows = summary_rows(results_root)
    if not rows:
        return rows
    with open(results_root / "summary.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # An empty cell: no seed was evaluated with this stopping rule.
            writer.writerow({k: ("" if np.isnan(v) else f"{v:.4f}") if isinstance(v, float) else v for k, v in row.items()})

    tasks = [task for task in TASKS if any(row["task"] == task for row in rows)]
    gates = [gate for gate in gate_styles(results_root) if any(row["gate"] == gate for row in rows)]
    cell = {(row["task"], row["gate"]): row["example_confidence_mean"] for row in rows}
    values = np.array([[cell.get((task, gate), np.nan) for gate in gates] for task in tasks])

    # At least 7.5 inches wide, so the title fits even with one or two gates.
    width, height = max(7.5, 2.6 + 1.5 * len(gates)), 1.9 + 0.6 * len(tasks)
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.pcolormesh(values, cmap=HEATMAP, vmin=0, vmax=1, edgecolors="white", linewidth=2)
    ax.invert_yaxis()
    for i, task in enumerate(tasks):
        for j, gate in enumerate(gates):
            value = values[i, j]
            text = "no run" if np.isnan(value) else f"{100 * value:.1f}"
            color = INK_SECONDARY if np.isnan(value) else text_color_on(HEATMAP(value))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=10, color=color)
    lengths = {row["task"]: row["test_length"] for row in rows}
    ax.set_xticks(np.arange(len(gates)) + 0.5, gates)
    ax.set_yticks(np.arange(len(tasks)) + 0.5, [f"{task} (n = {lengths[task]})" for task in tasks])
    ax.tick_params(length=0, colors=INK, labelsize=10)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 0.5, 1])
    colorbar.ax.set_yticklabels(["0", "50", "100"])
    colorbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8.5, length=0)
    colorbar.outline.set_visible(False)
    # Title and subtitle sit in a strip of fixed height above the heatmap.
    fig.text(0.02, 1 - 0.16 / height, "Accuracy at the paper's test length", va="top", fontsize=12, color=INK)
    fig.text(0.02, 1 - 0.44 / height, "Exact match in %, example_confidence stopping, mean over seeds. n = test length.",
             va="top", fontsize=9.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / height))
    fig.savefig(results_root / "summary.png", dpi=130, facecolor="white")
    plt.close(fig)
    return rows


def print_summary(rows: list, rules=STOPPING_RULES):
    """Print accuracy (%) at the paper's test length as a table: mean +- std over seeds."""
    if not rows:
        print("no finished run yet, so there is no accuracy to report")
        return
    width = max(14, max(len(row["gate"]) for row in rows))  # the gate column is as wide as the longest gate name
    print(f"\n{'task':15s} {'gate':{width}s} {'seeds':>5s} {'length':>6s}  " + "  ".join(f"{rule:>18s}" for rule in rules))
    for row in rows:
        cells = "  ".join(f"{'-':>18s}" if np.isnan(row[f"{rule}_mean"]) else
                          f"{100 * row[f'{rule}_mean']:11.1f} +- {100 * row[f'{rule}_std']:3.1f}" for rule in rules)
        print(f"{row['task']:15s} {row['gate']:{width}s} {row['n_seeds']:5d} {row['test_length']:6d}  {cells}")


def plot_all(results_root: Path) -> list:
    """Rebuild every figure under results_root. Returns the summary rows."""
    for task in TASKS:
        for path in (plot_task(results_root, task), plot_training(results_root, task)):
            if path:
                print(f"wrote {path}")
    rows = plot_summary(results_root)
    if rows:
        print(f"wrote {results_root / 'summary.png'} and {results_root / 'summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild all figures from the run folders.")
    parser.add_argument("--root", default="results", help="results folder (default: results)")
    folders = result_folders(Path(parser.parse_args().root))
    for folder in folders:  # the configs' training first, then each other setting
        print(f"\n{folder}/")
        print_summary(plot_all(folder))
    # Then compare_all.png, once for each number of training steps.
    print()
    for folder in {settings_of(folder).get("steps"): folder for folder in folders}.values():
        for task in TASKS:
            path = plot_task_all(folder, task)
            if path:
                print(f"wrote {path}")
