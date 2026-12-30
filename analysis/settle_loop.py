    mmary_sum: does the state settle when the information of the first one (farthest from "=") arrives?

Loads <results>/binary_sum/<gate>/seed<k>/model.pt, runs fresh test examples for 2T(n) loops, and
finds for every example
    settle       the first loop whose relative update (mean over the answer rows, as the
                 "converged" stopping rule measures it) is below converge_eps: where that rule stops
    settled_from the loop after the last loop at or above converge_eps (none if the state still
                 moves at the last loop): from here on it stays settled
    right_from   the first loop from which the answer stays right until the last loop
It relates these loops to each other and to the distance of the first and the last one from "=".
Nothing is trained; this runs on a CPU.

    uv run --extra cpu python -m analysis.settle_loop --results results/steps_30000_hold_10_window_2
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from looped.model import LoopedTransformer
from looped.tasks import TASKS, make_test_batch

TASK = "binary_sum"


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def analyse(model, n: int, samples: int, eps: float):
    batch = make_test_batch(TASK, samples, n)
    T = int(batch.n_loops[0])
    out = model(batch.x, n_loops=2 * T)
    mask = batch.mask == 1
    right = ((out.logits.argmax(-1) == batch.y) | ~mask).all(-1).numpy()          # (2T, B)
    update = ((out.update.nan_to_num(float("inf")) * mask).sum(-1) / mask.sum(-1)).numpy()  # (2T, B)
    loops = np.arange(1, 2 * T + 1)[:, None]

    below = update < eps
    settle = np.where(below.any(0), np.where(below, loops, 10**9).min(0), -1)
    settled_from = np.where(below[-1], np.where(~below, loops, 0).max(0) + 1, -1)
    right_from = np.where(right[-1], np.where(~right, loops, 0).max(0) + 1, -1)
    stop_right = right[np.where(settle > 0, settle, 2 * T) - 1, np.arange(samples)]

    bits = batch.x[:, :n].numpy()
    has_one = bits.sum(1) > 0
    dist_first = np.where(has_one, n - bits.argmax(1), -1)
    dist_last = np.where(has_one, 1 + bits[:, ::-1].argmax(1), -1)

    print(f"\n--- length {n} (T = {T}, {2 * T} loops, {samples} examples, converge_eps {eps:g})")
    print(f"state settles at some loop: {(settle > 0).mean():.0%}   stays settled to the end: "
          f"{(settled_from > 0).mean():.0%}   moves again after settling: "
          f"{((settle > 0) & (settled_from != settle)).mean():.0%}")
    print(f"answer right where the converged rule stops: {stop_right.mean():.0%}   "
          f"right at the last loop: {right[-1].mean():.0%}")
    for name, loop in (("settle", settle), ("settled_from", settled_from), ("right_from", right_from)):
        ok = (loop > 0) & has_one
        if ok.sum() < 3:
            print(f"{name:12}: too few examples")
            continue
        q = np.percentile(loop[ok], [10, 50, 90])
        print(f"{name:12} loop 10/50/90%: {q[0]:3.0f} / {q[1]:3.0f} / {q[2]:3.0f}   correlation with distance of "
              f"first one {correlation(loop[ok], dist_first[ok]):+.2f}, of last one "
              f"{correlation(loop[ok], dist_last[ok]):+.2f}")
    both = (settle > 0) & (right_from > 0) & has_one
    if both.sum() >= 3:
        gap = settle[both] - right_from[both]
        print(f"settle - right_from (examples right at the end): median {np.median(gap):+.0f}, "
              f"10/90% {np.percentile(gap, 10):+.0f} / {np.percentile(gap, 90):+.0f}, "
              f"settles before the answer is right: {(gap < 0).mean():.0%}, "
              f"within 2 loops after: {((gap >= 0) & (gap <= 2)).mean():.0%}, "
              f"correlation {correlation(settle[both], right_from[both]):+.2f}")
    ok = (settle > 0) & has_one
    print("median settle loop by distance of the first one from '=':")
    for lo in range(1, n + 1, 4):
        sel = ok & (dist_first >= lo) & (dist_first < lo + 4)
        sel_r = sel & (right_from > 0)
        if sel.sum():
            r = f"{np.median(right_from[sel_r]):5.1f}" if sel_r.sum() else "    -"
            print(f"   distance {lo:2}-{min(lo + 3, n):2}: settle {np.median(settle[sel]):5.1f}   "
                  f"right_from {r}   ({sel.sum()} examples)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--gate", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--lengths", type=int, nargs="+", default=[19, 24, 30, 40])
    a = p.parse_args()

    run = a.results / TASK / a.gate / f"seed{a.seed}"
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    task = TASKS[TASK]
    model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, gate=a.gate, **cfg["model"])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    torch.manual_seed(0)
    np.random.seed(0)
    eps = cfg.get("eval", {}).get("converge_eps", 1e-3)
    print(f"{run}: hold {cfg['train'].get('hold_loops', 0)}, window {cfg['model'].get('window')}")
    for n in a.lengths:
        analyse(model, n, a.samples, eps)


if __name__ == "__main__":
    main()
