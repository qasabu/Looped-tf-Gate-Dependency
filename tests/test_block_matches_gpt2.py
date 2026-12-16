"""Dev-only check: our TransformerStack computes the same function as Hugging Face GPT-2.

Needs `transformers` (dependency group `check`); the test is skipped without it.
Run with: uv run --extra cpu --group check pytest tests/
"""

import pytest
import torch

from looped.block import TransformerStack

transformers = pytest.importorskip("transformers")


def copy_gpt2_weights(gpt2, stack):
    """Copy a GPT2Model's weights into our stack. HF Conv1D stores weights as (in, out),
    nn.Linear as (out, in), so every Conv1D weight is transposed."""

    def copy_conv1d(conv, linear):
        linear.weight.copy_(conv.weight.T)
        linear.bias.copy_(conv.bias)

    with torch.no_grad():
        for hf_block, block in zip(gpt2.h, stack.blocks):
            block.ln_1.load_state_dict(hf_block.ln_1.state_dict())
            block.ln_2.load_state_dict(hf_block.ln_2.state_dict())
            copy_conv1d(hf_block.attn.c_attn, block.attn.qkv)
            copy_conv1d(hf_block.attn.c_proj, block.attn.out)
            copy_conv1d(hf_block.mlp.c_fc, block.mlp_in)
            copy_conv1d(hf_block.mlp.c_proj, block.mlp_out)
        stack.ln_f.load_state_dict(gpt2.ln_f.state_dict())


# (d_model, n_layer, n_head): the parity model, the multiplication model, and a small one.
@pytest.mark.parametrize("d_model, n_layer, n_head", [(256, 1, 64), (256, 4, 8), (32, 2, 4)])
def test_stack_matches_gpt2(d_model, n_layer, n_head):
    torch.manual_seed(0)
    config = transformers.GPT2Config(
        vocab_size=8, n_positions=64, n_embd=d_model, n_layer=n_layer, n_head=n_head,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, use_cache=False,
    )
    gpt2 = transformers.GPT2Model(config).eval()
    # With zero position embeddings, the normal forward equals the original forward_no_position.
    with torch.no_grad():
        gpt2.wpe.weight.zero_()

    stack = TransformerStack(d_model, n_layer, n_head).eval()
    copy_gpt2_weights(gpt2, stack)

    x = torch.randn(3, 17, d_model)
    with torch.no_grad():
        expected = gpt2(inputs_embeds=x).last_hidden_state
        actual = stack(x)
    assert torch.allclose(actual, expected, atol=1e-5), (actual - expected).abs().max()


def test_init_matches_gpt2_scheme():
    torch.manual_seed(0)
    n_layer = 4
    stack = TransformerStack(d_model=256, n_layer=n_layer, n_head=8)
    block = stack.blocks[0]
    assert abs(block.attn.qkv.weight.std().item() - 0.02) < 0.002
    assert abs(block.mlp_in.weight.std().item() - 0.02) < 0.002
    scaled = 0.02 / (2 * n_layer) ** 0.5
    assert abs(block.attn.out.weight.std().item() - scaled) < 0.001
    assert abs(block.mlp_out.weight.std().item() - scaled) < 0.001
    assert all(p.abs().sum() == 0 for name, p in stack.named_parameters() if name.endswith("bias"))
