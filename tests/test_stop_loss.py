"""The stop loss: the gate of the mask positions is open up to the example's own loop and
closed in every loop after it. Also the stop gate itself."""

import torch

from looped.gates import build_gate
from looped.model import LoopedTransformer
from looped.tasks import Batch
from looped.train import stop_loss

N_LOOPS = 8


def example_batch():
    """Three examples of 2, 4 and 5 bits, laid out like parity: the mask covers '=' and the padding."""
    n_loops = torch.tensor([2, 4, 5])
    x = torch.zeros(3, 7, dtype=torch.long)
    mask = torch.zeros(3, 7, dtype=torch.long)
    for i, n in enumerate(n_loops):
        mask[i, n:] = 1
    return Batch(x, torch.zeros_like(x), mask, n_loops)


def target_gate(batch):
    """(N_LOOPS, B, T): 1 in the loops up to each example's own loop, 0 after."""
    loops = torch.arange(1, N_LOOPS + 1)
    return (loops[:, None] <= batch.n_loops[None, :]).float()[:, :, None].expand(N_LOOPS, 3, 7)


def test_a_gate_that_closes_after_the_own_loop_has_no_loss():
    batch = example_batch()
    right = target_gate(batch)
    assert stop_loss(right.clamp(1e-6, 1 - 1e-6), batch) < 1e-5
    assert stop_loss(1 - right.clamp(1e-6, 1 - 1e-6), batch) > 10      # open and closed swapped
    assert stop_loss(torch.full((N_LOOPS, 3, 7), 0.999), batch) > 1    # a gate that never closes


def test_only_the_mask_positions_count():
    batch = example_batch()
    gate = target_gate(batch).clamp(1e-6, 1 - 1e-6)
    changed = gate.clone()
    changed[:, batch.mask == 0] = 0.5   # the gate of the input positions may do anything
    assert torch.equal(stop_loss(gate, batch), stop_loss(changed, batch))


def test_the_stop_gate_is_one_value_per_row_and_starts_open():
    torch.manual_seed(0)
    gate = build_gate("stop", d_model=16)
    z = gate(h_prev=torch.randn(2, 5, 16), proposal=torch.randn(2, 5, 16), x_emb=torch.randn(2, 5, 16), step=0)
    assert z.shape == (2, 5, 1)
    assert (z > 0.99).all()


def test_the_model_returns_the_gate_with_a_gradient_only_if_it_has_a_gate():
    x = torch.randint(0, 4, (2, 6))
    for name, has_gradient in [("stop", True), ("state_only", True), ("none", False)]:
        model = LoopedTransformer(vocab_size=6, embedding="onehot_linear", d_model=16, n_layer=1, n_head=2, gate=name)
        assert model(x, n_loops=3).gate.requires_grad == has_gradient
