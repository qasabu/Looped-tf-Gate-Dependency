"""The optional attention window: a row reads only itself and the rows right before it."""

import torch

from looped.block import TransformerStack
from looped.model import LoopedTransformer


def test_information_moves_one_row_per_loop_with_window_2():
    torch.manual_seed(0)
    model = LoopedTransformer(vocab_size=6, embedding="onehot_linear", d_model=32, n_layer=1, n_head=4,
                              gate="none", window=2).eval()
    x = torch.tensor([[0, 1, 1, 0, 1, 0, 0, 2, 3]])
    changed = x.clone()
    changed[0, 2] = 0                                   # another bit in row 2
    with torch.no_grad():
        a, b = model(x, n_loops=4).logits, model(changed, n_loops=4).logits   # (loops, 1, T, V)
    for loop in range(1, 5):
        same = (a[loop - 1, 0] == b[loop - 1, 0]).all(dim=-1)                # (T,)
        assert same[:2].all(), "rows before the changed row never see it"
        assert same[2 + loop + 1:].all(), f"after {loop} loops the change has reached at most row {2 + loop}"
    assert not (a[0, 0, 3] == b[0, 0, 3]).all(), "the next row sees the change in the first loop"


def test_first_row_reads_the_empty_row():
    torch.manual_seed(0)
    stack = TransformerStack(d_model=32, n_layer=1, n_head=4, window=2).eval()
    x = torch.randn(1, 5, 32)
    with torch.no_grad():
        before = stack(x)
        stack.blocks[0].attn.empty.add_(1.0)
        after = stack(x)
    assert not torch.equal(before[0, 0], after[0, 0]), "the first row has the empty row in its window"
    assert torch.equal(before[0, 1:], after[0, 1:]), "with window 2 no other row reads it"


def test_without_window_the_stack_has_no_extra_weights():
    names = [name for name, _ in TransformerStack(d_model=32, n_layer=1, n_head=4).named_parameters()]
    assert not any("empty" in name for name in names)
