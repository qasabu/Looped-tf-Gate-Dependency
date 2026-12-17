"""The training loss: at each example's own loop (Fan et al.), and optionally also at the
hold_loops loops after it."""

import torch
import torch.nn.functional as F

from looped.tasks import Batch
from looped.train import loss_at_own_loop

N_LOOPS, VOCAB = 9, 6


def example_batch():
    """Three examples of 2, 4 and 5 bits, laid out like parity: the mask covers '=' and the padding."""
    n_loops = torch.tensor([2, 4, 5])
    x = torch.zeros(3, 7, dtype=torch.long)
    y = torch.randint(0, VOCAB, (3, 7))
    mask = torch.zeros(3, 7, dtype=torch.long)
    for i, n in enumerate(n_loops):
        mask[i, n:] = 1
    return Batch(x, y, mask, n_loops)


def loss_at(logits, batch, loops):
    """Cross-entropy over all mask positions of the batch, reading example i at loop loops[i]."""
    keep = batch.mask == 1
    read = torch.stack([logits[loop - 1, i] for i, loop in enumerate(loops)])
    return F.cross_entropy(read[keep], batch.y[keep])


def test_without_hold_it_is_the_loss_at_the_own_loop():
    torch.manual_seed(0)
    batch, logits = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB)
    assert torch.equal(loss_at_own_loop(logits, batch), loss_at(logits, batch, [2, 4, 5]))
    assert torch.equal(loss_at_own_loop(logits, batch, hold_loops=0), loss_at(logits, batch, [2, 4, 5]))


def test_hold_is_the_mean_over_the_own_loop_and_the_loops_after_it():
    torch.manual_seed(0)
    batch, logits = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB)
    expected = torch.stack([loss_at(logits, batch, [2 + extra, 4 + extra, 5 + extra]) for extra in range(4)]).mean()
    assert torch.allclose(loss_at_own_loop(logits, batch, hold_loops=3), expected)


def test_hold_ignores_the_loops_before_the_own_loop_and_after_the_hold():
    torch.manual_seed(0)
    batch, logits = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB)
    changed = logits.clone()
    changed[0] += 5.0   # loop 1: before every example's own loop
    changed[8] += 5.0   # loop 9: after the last held loop of the longest example (5 + 3 = 8)
    assert torch.equal(loss_at_own_loop(logits, batch, hold_loops=3), loss_at_own_loop(changed, batch, hold_loops=3))
