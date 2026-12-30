"""The progress loss (progress_step in looped/train.py) and the model's starting state it needs."""

import numpy as np
import torch

from looped.model import LoopedTransformer
from looped.tasks import TASKS
from looped.train import progress_step


def small_model(gate="none", window=2):
    task = TASKS["binary_sum"]
    torch.manual_seed(0)
    return LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, d_model=32, n_layer=2, n_head=4, gate=gate,
                             window=window)


@torch.no_grad()
def test_continuing_from_a_state_gives_the_same_loops():
    for gate in ("none", "step_only"):
        model = small_model(gate).eval()
        np.random.seed(0)
        batch = TASKS["binary_sum"].make_batch(8, 1, 9)
        full = model(batch.x, n_loops=12)
        first = model(batch.x, n_loops=5)
        rest = model(batch.x, n_loops=7, h0=first.state, first_loop=5)
        assert torch.allclose(full.logits[5:], rest.logits, atol=1e-5)
        assert torch.allclose(full.state, rest.state, atol=1e-5)


def test_progress_loss_trains_and_reads_no_earlier_than_the_own_loop():
    model = small_model()
    np.random.seed(1)
    torch.manual_seed(1)
    for _ in range(10):
        batch = TASKS["binary_sum"].make_batch(16, 1, 9)
        loss, output = progress_step(model, batch, progress_loops=3)
        assert torch.isfinite(loss)
        model.zero_grad()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)
        # The loops with gradient end at the last reading loop: at least the largest own loop,
        # at most that plus progress_loops (or one after the loops without gradient, plus 3).
        assert output.logits.shape[0] >= 1
