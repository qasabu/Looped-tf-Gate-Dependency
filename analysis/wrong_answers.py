"""binary_sum: what do the wrong answers look like?

Loads <results>/binary_sum/<gate>/seed<k>/model.pt, runs fresh test examples of a few lengths, and
reads the answer at one loop (the last of 2T(n) loops by default, or loop T with --at T). For each
wrong answer it decodes the predicted count and reports
    - how far it is from the true count (predicted - true), and whether it is off by a power of two
      (a single wrong bit) or has the wrong number of digits;
    - which bit positions are wrong;
    - the error rate by the true count;
    - whether the predicted count equals the ones in only a part of the input.
Nothing is trained; this runs on a CPU.

    uv run --extra cpu python -m analysis.wrong_answers --results results/steps_30000_hold_10_window_2
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from looped.model import LoopedTransformer
from looped.tasks import TASKS, make_test_batch

TASK = "binary_sum"


def decode(tokens: np.ndarray) -> int | None:
    """Count from answer tokens (LSB first, ended by padding). None if a non-bit appears before the end."""
    value, bits = 0, []
    for t in tokens:
        if t in (0, 1):
            bits.append(int(t))
        else:
            break
    rest = tokens[len(bits):]
    if any(t in (0, 1) for t in rest):  # a bit after the padding started: not a well-formed number
        return None
    for j, b in enumerate(bits):
        value |= b << j
    return value


@torch.no_grad()
def analyse(model, n: int, samples: int, at: str):
    batch = make_test_batch(TASK, samples, n)
    T = int(batch.n_loops[0])
    loop = T if at == "T" else 2 * T
    logits = model(batch.x, n_loops=loop).logits[-1]                           # (B, len, V)
    pred = logits.argmax(-1).numpy()
    y, mask = batch.y.numpy(), batch.mask.numpy() == 1
    right = ((pred == y) | ~mask).all(-1)
    bits = batch.x[:, :n].numpy()
    ones = bits.sum(1)

    print(f"\n--- length {n}, answer read at loop {loop} (T = {T}), {samples} examples: "
          f"{right.mean():.0%} right")
    wrong = np.flatnonzero(~right)
    if len(wrong) == 0:
        return
    predicted = [decode(pred[i, n:]) for i in wrong]
    malformed = sum(p is None for p in predicted)
    diffs = np.array([p - ones[i] for p, i in zip(predicted, wrong) if p is not None])
    single_bit = np.mean([d != 0 and (abs(d) & (abs(d) - 1)) == 0 for d in diffs]) if len(diffs) else 0
    print(f"wrong: {len(wrong)}   malformed (bit after padding): {malformed}")
    if len(diffs):
        print(f"predicted - true: median {np.median(diffs):+.0f}, mean {diffs.mean():+.1f}, "
              f"|diff| <= 1: {np.mean(np.abs(diffs) <= 1):.0%}, <= 2: {np.mean(np.abs(diffs) <= 2):.0%}, "
              f"too low: {np.mean(diffs < 0):.0%}, too high: {np.mean(diffs > 0):.0%}, "
              f"off by a power of two: {single_bit:.0%}")
        common = Counter(diffs.tolist()).most_common(6)
        print("most common differences: " + ", ".join(f"{d:+d} ({c})" for d, c in common))

    # Which answer positions are wrong (position j = bit j of the count, LSB first)?
    width = int(ones.max()).bit_length() + 1
    wrong_pos = ((pred[wrong, n:n + width] != y[wrong, n:n + width]) & mask[wrong, n:n + width]).mean(0)
    print("share of wrong answers with bit j wrong: " +
          "  ".join(f"b{j} {w:.0%}" for j, w in enumerate(wrong_pos)))

    # Error rate by true count.
    print("error rate by true count:")
    for lo in range(0, n + 1, 4):
        sel = (ones >= lo) & (ones < lo + 4)
        if sel.sum() >= 5:
            print(f"   count {lo:2}-{lo + 3:2}: {1 - right[sel].mean():5.0%} wrong  ({sel.sum()} examples)")

    # Does the predicted count equal the ones in only the last m bits (the bits nearest "=")?
    if len(diffs):
        suffix = np.cumsum(bits[:, ::-1], axis=1)                              # ones in the last m bits
        matches, rows = Counter(), 0
        for p, i in zip(predicted, wrong):
            if p is None:
                continue
            rows += 1
            hit = np.flatnonzero(suffix[i] == p)
            if len(hit):
                matches["equals ones in some suffix"] += 1
        print(f"wrong answers equal to the ones in the last m bits for some m: "
              f"{matches['equals ones in some suffix'] / max(rows, 1):.0%} (any count up to the true one would match)")
        low = diffs < 0
        if low.any():
            print(f"of the too-low answers, missing ones: median {np.median(-diffs[low]):.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--gate", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--lengths", type=int, nargs="+", default=[24, 30, 40])
    p.add_argument("--at", choices=["T", "last"], default="last", help="read the answer at loop T or 2T")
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
        analyse(model, n, a.samples, a.at)


if __name__ == "__main__":
    main()
