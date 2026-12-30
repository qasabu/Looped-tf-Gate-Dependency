"""The learned attention window (window "learn<W>"): each head learns how far it reads."""

import pytest
import torch

from looped.block import TransformerStack, parse_window
from looped.model import LoopedTransformer


def test_parse_window():
    assert parse_window(None) is None and parse_window("") is None
    assert parse_window("3") == 3 and parse_window(2) == 2
    assert parse_window("learn") == "learn2" and parse_window("learn5") == "learn5"
    for bad in ("0", "learn0", "learnx", "soft"):
        with pytest.raises(ValueError):
            parse_window(bad)


def test_starts_at_the_given_width_and_reports_it():
    stack = TransformerStack(d_model=32, n_layer=2, n_head=4, window="learn3")
    learned = stack.learned_window()
    assert len(learned) == 2 and len(learned[0]["width"]) == 4
    assert learned[0]["width"] == pytest.approx([3.0] * 4)
    assert TransformerStack(d_model=32, n_layer=1, n_head=4, window=2).learned_window() is None


def test_hard_edge_at_width_2_is_window_2():
    """With a very sharp edge, the learned window of width 2 reads exactly what window 2 reads."""
    torch.manual_seed(0)
    fixed = TransformerStack(d_model=32, n_layer=1, n_head=4, window=2).eval()
    learned = TransformerStack(d_model=32, n_layer=1, n_head=4, window="learn2").eval()
    learned.load_state_dict(fixed.state_dict(), strict=False)
    with torch.no_grad():
        learned.blocks[0].attn.log_softness.fill_(-6.0)   # softness 0.0025 rows: a hard edge
        x = torch.randn(2, 7, 32)
        assert torch.allclose(fixed(x), learned(x), atol=1e-5)


def test_width_and_softness_get_gradients():
    model = LoopedTransformer(vocab_size=6, embedding="onehot_linear", d_model=32, n_layer=1, n_head=4,
                              gate="none", window="learn2")
    x = torch.randint(0, 6, (3, 9))
    model(x, n_loops=3).logits.square().mean().backward()
    attn = model.stack.blocks[0].attn
    assert attn.width_raw.grad.abs().sum() > 0 and attn.log_softness.grad.abs().sum() > 0
