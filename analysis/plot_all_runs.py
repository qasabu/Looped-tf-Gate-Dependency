"""Every finished run of one task in one figure, whatever its training: all result folders,
including runs with different numbers of training steps (which compare_all.png keeps apart).

A line is one training setting (gate, window, hold, stop, steps), read from each run's
config.yaml: the mean over its seeds, with a band from the lowest to the highest seed.
Six panels: accuracy by input length under the four stopping rules, and accuracy after each
loop at the longest training length and at the paper's test length.

    uv run --extra cpu python -m analysis.plot_all_runs --task binary_sum

Writes results/all_runs_<task>.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from looped.plots import AXIS, INK, INK_SECONDARY, TRAIN_BAND, plt, style_axis

# Categorical slots in fixed order (validated default palette of the dataviz guide).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
HAND_BUILT = "hand-built weights, no training (analysis/construct_counter.py)"
RULES = [("oracle", "oracle: read at loop T(n)"),
         ("converged", "converged: first loop where the state stops changing"),
         ("batch_confidence", "batch confidence: one most confident loop for all (paper)"),
         ("example_confidence", "example confidence: each example's most confident loop")]


def setting_of(config: dict) -> tuple:
    """(sort key, label) of a run's training setting, read from its config.yaml."""
    model, train = config["model"], config["train"]
    parts = [f"gate {config['gate']}"]
    parts.append(f"window {model['window']}" if model.get("window") else "no window")
    if train.get("hold_loops"):
        parts.append(f"hold {train['hold_loops']}")
    if train.get("stop_loops"):
        parts.append(f"stop {train['stop_loops']}")
    if train.get("progress_loops"):
        parts.append(f"progress {train['progress_loops']}")
    parts.append(f"{train['steps']:,} steps")
    return (config["gate"], str(model.get("window")), train.get("hold_loops", 0), train.get("stop_loops", 0),
            train.get("progress_loops", 0), train["steps"]), ", ".join(parts)


def load(results: Path, task: str) -> dict:
    """{label: [metrics, ...]} for every finished run of the task under results/. Settings are in
    the order their first run finished, so a new setting takes the next color and the colors of
    the others stay as they were."""
    groups, finished = {}, {}
    for metrics_file in sorted(results.glob(f"**/{task}/*/seed*/metrics.json")):
        config = yaml.safe_load((metrics_file.parent / "config.yaml").read_text())
        _, label = setting_of(config)
        groups.setdefault(label, []).append(json.loads(metrics_file.read_text()))
        finished[label] = min(finished.get(label, float("inf")), metrics_file.stat().st_mtime)
    groups = {label: groups[label] for label in sorted(groups, key=finished.get)}
    # The hand-built model of analysis/construct_counter.py, if it was evaluated: last, so the
    # colors of the trained runs stay as they were.
    built = results / "construct_counter.json" if task == "binary_sum" else None
    if built and built.exists():
        groups[HAND_BUILT] = [json.loads(built.read_text())["evaluate"]]
    return groups


def draw(ax, x, values, color):
    values = np.array(values, dtype=float)
    ax.plot(x, values.mean(axis=0), color=color, lw=2)
    if len(values) > 1:
        ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15, lw=0)


def plot_all_runs(results: Path, task: str) -> Path:
    groups = load(results, task)
    if not groups:
        raise SystemExit(f"no finished runs of {task} under {results}/")
    first = next(iter(groups.values()))[0]
    lengths, test_length, longest = first["lengths"], first["paper_test_length"], first["max_train_digits"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.79, bottom=0.07, wspace=0.22, hspace=0.38)
    fig.suptitle(f"{task}: every finished run", x=0.05, ha="left", fontsize=15, color=INK)
    fig.text(0.05, 0.925, "Line = mean over seeds, band = lowest to highest seed. "
             "Grey band = training lengths, dashed line = the paper's test length.",
             fontsize=9.5, color=INK_SECONDARY)

    for ax, (rule, title) in zip([axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]], RULES):
        style_axis(ax, title, "input length", "exact-match accuracy")
        ax.axvspan(lengths[0], longest, color=TRAIN_BAND, lw=0, zorder=0)
        ax.axvline(test_length, color=INK_SECONDARY, lw=1, ls="--")
        for color, runs in zip(COLORS, groups.values()):
            draw(ax, lengths, [run["accuracy"][rule] for run in runs], color)
        ax.set_xlim(lengths[0], lengths[-1])

    for ax, length in [(axes[1, 1], longest), (axes[1, 2], test_length)]:
        where = "longest training length" if length == longest else "paper's test length"
        style_axis(ax, f"Accuracy after each loop, input length {length} ({where})", "loop", "exact-match accuracy")
        stop = None
        for color, runs in zip(COLORS, groups.values()):
            curves = [run["curves"][str(length)] for run in runs if str(length) in run["curves"]]
            if curves:
                stop = curves[0]["oracle_loops"]
                n = min(len(curve["accuracy"]) for curve in curves)
                draw(ax, range(1, n + 1), [curve["accuracy"][:n] for curve in curves], color)
        if stop:
            ax.axvline(stop, color=AXIS, lw=1, ls=":")
            ax.text(stop + 0.4, 1.06, f"T(n) = {stop}", fontsize=9, color=INK_SECONDARY)

    for ax in axes.flat:
        ax.set_ylim(-0.03, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    handles = [plt.Line2D([], [], color=color, lw=2.5) for color in COLORS[:len(groups)]]
    labels = [label if label == HAND_BUILT else f"{label}  ({len(runs)} seed{'s' if len(runs) > 1 else ''})"
              for label, runs in groups.items()]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.905), ncol=1 if len(groups) <= 4 else 2,
               frameon=False,
               fontsize=10, labelcolor=INK)

    path = results / f"all_runs_{task}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="binary_sum")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(plot_all_runs(args.results, args.task))
