"""How one finished run does on its task, in two panels: accuracy by input length under the four
stopping rules, and accuracy after each loop at the paper's test length. Reads only the saved
metrics.json and config.yaml, and writes performance.png next to them.

    uv run --extra cpu python -m analysis.plot_run results/window_2/binary_sum/none/seed0
"""

import argparse
import json
from pathlib import Path

import yaml

from looped.plots import AXIS, INK, INK_SECONDARY, TRAIN_BAND, plt, style_axis

# (stopping rule, legend text, short label at the line's end, color)
RULES = [
    ("oracle", "oracle: told the right loop", "oracle", "#257de0"),
    ("converged", "converged: when the state stops changing", "converged", "#f47230"),
    ("example_confidence", "example confidence: each example's most confident loop", "example conf.", "#00b894"),
    ("batch_confidence", "batch confidence: one most confident loop for all", "batch conf.", "#f2a600"),
]


def plot_run(run_dir: Path) -> Path:
    run = json.loads((run_dir / "metrics.json").read_text())
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    lengths, test_length, longest = run["lengths"], run["paper_test_length"], run["max_train_digits"]
    window = config["model"].get("window")

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.27, wspace=0.3)
    fig.suptitle(f"{run['task']}: gate {run['gate']}, {f'window {window}' if window else 'no window'}, "
                 f"seed {run['seed']}", x=0.06, ha="left", fontsize=14, color=INK)

    style_axis(left, "Accuracy by input length", "input length", "exact-match accuracy")
    left.axvspan(lengths[0], longest, color=TRAIN_BAND, lw=0, zorder=0)
    left.text((lengths[0] + longest) / 2, 1.06, "training lengths", ha="center", fontsize=9, color=INK_SECONDARY)
    left.axvline(test_length, color=INK_SECONDARY, lw=1, ls="--")
    left.text(test_length + 0.4, 1.06, f"paper's test length ({test_length})", fontsize=9, color=INK_SECONDARY)
    ends = []
    for rule, text, short, color in RULES:
        left.plot(lengths, run["accuracy"][rule], color=color, lw=2, label=text)
        ends.append((run["accuracy"][rule][-1], short))
    height = -1.0
    for value, short in sorted(ends, key=lambda end: end[0]):  # push labels apart where lines end together
        height = max(value, height + 0.06)
        left.text(lengths[-1] + 0.6, height, short, va="center", fontsize=9, color=INK)
    left.set_xlim(lengths[0], lengths[-1])
    fig.legend(*left.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.05, 0.02), ncol=2,
               frameon=False, fontsize=9, labelcolor=INK)

    curve = run["curves"][str(test_length)]
    accuracy, stop = curve["accuracy"], curve["oracle_loops"]
    style_axis(right, f"Accuracy after each loop, input length {test_length}", "loop", "exact-match accuracy")
    right.axvline(stop, color=AXIS, lw=1, ls="--")
    right.plot(range(1, len(accuracy) + 1), accuracy, color=RULES[0][3], lw=2)
    for loop, dx, dy, where in [(stop, 0.8, 0.0, f"loop {stop}, where oracle reads"),
                                (len(accuracy), 0, 0.06, "last loop")]:
        value = accuracy[loop - 1]
        right.plot(loop, value, "o", ms=8, color=RULES[0][3], mec="white", mew=2, clip_on=False, zorder=3)
        right.text(loop + dx, value + dy, f"{value:.1%} ({where})", va="center",
                   ha="left" if dx else "right", fontsize=9, color=INK)
    right.set_xlim(1, len(accuracy))
    for ax in (left, right):
        ax.set_ylim(-0.03, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    path = run_dir / "performance.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="folder of one finished run, with its metrics.json")
    print(plot_run(parser.parse_args().run_dir))
