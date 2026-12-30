"""The hand-built binary_sum model in analysis/construct_counter.py: right at loop T(n) and still the
same answer at loop 2T(n), also beyond the training lengths."""

import numpy as np
import torch

from analysis.construct_counter import build
from looped.tasks import make_test_batch


@torch.no_grad()
def test_counts_and_keeps_the_answer():
    model = build()
    np.random.seed(0)
    for n in (1, 2, 7, 25):
        batch = make_test_batch("binary_sum", 32, n)
        logits = model(batch.x, n_loops=2 * n).logits
        mask = batch.mask == 1
        for loop in (n, 2 * n):
            right = ((logits[loop - 1].argmax(-1) == batch.y) | ~mask).all(-1)
            assert right.all(), f"length {n}, loop {loop}: {right.float().mean():.0%} right"
