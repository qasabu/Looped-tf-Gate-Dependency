"""Stability against counting, for every finished run of a task (binary_sum or parity).

For each model (each seed of each training setting under results/) and a few input lengths, it runs
fresh test examples for 2T(n) loops and measures
    C  counting: exact-match accuracy at loop T(n), the oracle
    S  stability: the share of examples whose answer at loop 2T(n) is the same as at loop T(n),
       whether that answer is right or wrong
    S_right  the share of the examples right at T(n) that are still right at 2T(n)
The hypothesis to test: S + C is about constant over training settings (more hold, less counting).
Nothing is trained; this runs on a CPU.

    uv run --extra cpu python -m analysis.stability_vs_counting --task binary_sum

Writes results/stability_vs_counting_<task>.csv and .png.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from analysis.plot_all_runs import COLORS, HAND_BUILT, setting_of
from looped.model import LoopedTransformer
from looped.plots import INK, INK_SECONDARY, plt, style_axis
from looped.tasks import TASKS, make_test_batch


@torch.no_grad()
def measure(model, task: str, n: int, samples: int) -> dict:
    batch = make_test_batch(task, samples, n)
    T = int(batch.n_loops[0])
    logits = model(batch.x, n_loops=2 * T).logits
    mask = batch.mask == 1
    at_T, at_end = logits[T - 1].argmax(-1), logits[-1].argmax(-1)
    right_T = ((at_T == batch.y) | ~mask).all(-1)
    right_end = ((at_end == batch.y) | ~mask).all(-1)
    same = ((at_T == at_end) | ~mask).all(-1)
    return {"C": right_T.float().mean().item(), "S": same.float().mean().item(),
            "S_right": (right_end & right_T).float().sum().item() / max(right_T.sum().item(), 1),
            "right_end": right_end.float().mean().item()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--task", default="binary_sum")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--lengths", type=int, nargs="+", default=[24, 30, 40])
    p.add_argument("--plot-only", action="store_true",
                   help="redraw the figure from the saved .csv instead of measuring again")
    a = p.parse_args()

    out = a.results / f"stability_vs_counting_{a.task}"
    rows, order = [], {}
    runs = sorted(a.results.glob(f"**/{a.task}/*/seed*/model.pt"))
    for model_file in runs:
        run = model_file.parent
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        _, label = setting_of(cfg)
        order[label] = min(order.get(label, float("inf")), (run / "metrics.json").stat().st_mtime)
        if a.plot_only:
            continue
        task = TASKS[a.task]
        model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, gate=cfg["gate"], **cfg["model"])
        model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True))
        model.eval()
        torch.manual_seed(0)
        np.random.seed(0)
        for n in a.lengths:
            m = measure(model, a.task, n, a.samples)
            rows.append({"setting": label, "seed": cfg["seed"], "length": n, **m, "S+C": m["S"] + m["C"]})
            print(f"{label:45} seed {cfg['seed']}  n={n:2}  C {m['C']:6.1%}  S {m['S']:6.1%}  "
                  f"S_right {m['S_right']:6.1%}  S+C {m['S'] + m['C']:5.2f}", flush=True)

    if a.plot_only:
        with open(out.with_suffix(".csv")) as f:
            rows = [{k: (v if k == "setting" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    else:
        with open(out.with_suffix(".csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    labels = sorted(order, key=order.get)                     # same colour order as plot_all_runs
    # The hand-built model of analysis/construct_counter.py, if it was evaluated, as the last setting.
    built = a.results / "construct_counter.json"
    if a.task == "binary_sum" and built.exists():
        for n, m in json.loads(built.read_text())["stability"].items():
            rows.append({"setting": HAND_BUILT, "seed": 0, "length": int(n), "S": m["S"], "C": m["C"]})
        labels.append(HAND_BUILT)
    fig, axes = plt.subplots(1, len(a.lengths), figsize=(5.2 * len(a.lengths), 6.4), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.06, right=0.98, top=0.66, bottom=0.11, wspace=0.25)
    fig.suptitle(f"{a.task}: stability against counting", x=0.06, ha="left", fontsize=15, color=INK)
    fig.text(0.06, 0.9, "One point per seed. C = accuracy at loop T(n) (oracle). S = share of examples whose "
             "answer at loop 2T(n) equals the answer at loop T(n).\nDotted line: S + C = 100%.",
             fontsize=9.5, color=INK_SECONDARY)
    for ax, n in zip(axes, a.lengths):
        style_axis(ax, f"input length {n}", "S: stability (answer at 2T = answer at T)", "C: accuracy at loop T")
        ax.plot([0, 1], [1, 0], ls=":", color=INK_SECONDARY, lw=1)
        for i, label in enumerate(labels):
            pts = [(r["S"], r["C"]) for r in rows if r["setting"] == label and r["length"] == n]
            if pts:
                s, c = zip(*pts)
                star = label == HAND_BUILT
                ax.scatter(s, c, s=260 if star else 70, marker="*" if star else "o", color=COLORS[i % len(COLORS)],
                           edgecolor="white", linewidth=2 if not star else 1.2, zorder=4 if star else 3, label=label)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.06, 0.86), ncol=2, frameon=False, fontsize=9.5)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print(f"wrote {out.with_suffix('.png')}" if a.plot_only else
          f"wrote {out.with_suffix('.csv')} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
