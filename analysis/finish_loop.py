"""binary_sum: at which loop does each example's answer appear, and what in the input decides it?

Loads <results>/binary_sum/<gate>/seed<k>/model.pt, runs fresh test examples of a few lengths for
2T(n) loops, and finds for every example
    first_right   the first loop where the whole answer is right
    right_from    the first loop from which the answer stays right until the last loop
                  (none if it is wrong at the last loop)
Then it relates these loops to the input: the number of ones, and how far the first and the last
one stand from the "=" row (distance n - position). Nothing is trained; this runs on a CPU.

    uv run --extra cpu python -m analysis.finish_loop --results results/steps_30000_hold_10_window_2
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from looped.model import LoopedTransformer
from looped.tasks import TASKS, make_test_batch

TASK = "binary_sum"


@torch.no_grad()
def per_example(model, n_digits: int, n_samples: int) -> dict:
    batch = make_test_batch(TASK, n_samples, n_digits)
    T = int(batch.n_loops[0])
    logits = model(batch.x, n_loops=2 * T).logits                               # (2T, B, len, V)
    mask = batch.mask == 1
    right = ((logits.argmax(-1) == batch.y) | ~mask).all(-1).numpy()           # (2T, B)
    loops = np.arange(1, 2 * T + 1)[:, None]
    first_right = np.where(right.any(0), np.where(right, loops, 10**9).min(0), -1)
    # right_from: the loop after the last wrong loop, if the last loop is right.
    wrong_loops = np.where(~right, loops, 0).max(0)
    right_from = np.where(right[-1], wrong_loops + 1, -1)

    bits = batch.x[:, :n_digits].numpy()
    ones = bits.sum(1)
    has_one = ones > 0
    first_one = np.where(has_one, bits.argmax(1), -1)                          # position from the start
    last_one = np.where(has_one, n_digits - 1 - bits[:, ::-1].argmax(1), -1)
    return {"T": T, "right": right, "first_right": first_right, "right_from": right_from, "ones": ones,
            "has_one": has_one, "dist_first_one": np.where(has_one, n_digits - first_one, -1),
            "dist_last_one": np.where(has_one, n_digits - last_one, -1)}


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def report(d, n):
    T = d["T"]
    print(f"\n--- length {n} (T = {T}, {2 * T} loops, {len(d['ones'])} examples)")
    right_at_T = d["right"][T - 1].mean()
    print(f"right at loop T: {right_at_T:.0%}   right at the last loop: {d['right'][-1].mean():.0%}   "
          f"never right: {(d['first_right'] < 0).mean():.0%}")
    for name in ("first_right", "right_from"):
        loop = d[name]
        ok = (loop > 0) & d["has_one"]
        if ok.sum() < 3:
            print(f"{name}: too few examples")
            continue
        q = np.percentile(loop[ok], [10, 50, 90])
        print(f"{name:12} loop: 10% / median / 90% = {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f}   "
              f"correlation with  ones {correlation(loop[ok], d['ones'][ok]):+.2f}   "
              f"dist. of first one {correlation(loop[ok], d['dist_first_one'][ok]):+.2f}   "
              f"dist. of last one {correlation(loop[ok], d['dist_last_one'][ok]):+.2f}")
    # The loop that matters most, by the distance of the first one from "=" (bins of 4 rows).
    ok = (d["right_from"] > 0) & d["has_one"]
    if ok.sum() >= 3:
        print("right_from by distance of the first one from '=':")
        dist, loop = d["dist_first_one"], d["right_from"]
        for lo in range(1, n + 1, 4):
            sel = ok & (dist >= lo) & (dist < lo + 4)
            if sel.sum():
                print(f"   distance {lo:2}-{min(lo + 3, n):2}: median loop {np.median(loop[sel]):5.1f}  ({sel.sum()} examples)")
    # Which examples are wrong at the last loop?
    wrong = ~d["right"][-1] & d["has_one"]
    if 0 < wrong.sum() < len(wrong):
        rightish = d["right"][-1] & d["has_one"]
        print(f"wrong at the last loop vs right: mean ones {d['ones'][wrong].mean():.1f} vs "
              f"{d['ones'][rightish].mean():.1f}, mean distance of first one {d['dist_first_one'][wrong].mean():.1f} vs "
              f"{d['dist_first_one'][rightish].mean():.1f}")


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
    print(f"{run}: hold {cfg['train'].get('hold_loops', 0)}, window {cfg['model'].get('window')}")
    for n in a.lengths:
        report(per_example(model, n, a.samples), n)


if __name__ == "__main__":
    main()
