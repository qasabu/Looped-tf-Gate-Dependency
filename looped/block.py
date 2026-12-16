"""GPT-2-style transformer stack in plain PyTorch, without positional encoding.

This rebuilds Hugging Face's GPT2Model exactly as Fan et al. use it (their
`forward_no_position`): pre-LayerNorm blocks with causal attention, then a final
LayerNorm. The final LayerNorm is part of the stack, so it runs on every loop.
tests/test_block_matches_gpt2.py checks the outputs against Hugging Face GPT-2.
"""

import math

import torch.nn as nn
import torch.nn.functional as F

LAYER_NORM_EPS = 1e-5
INIT_STD = 0.02


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)  # query, key and value in one layer
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        # (B, T, d) -> (B, n_head, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # scale 1/sqrt(head_dim)
        return self.out(y.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.mlp_in = nn.Linear(d_model, 4 * d_model)
        self.mlp_out = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp_out(F.gelu(self.mlp_in(self.ln_2(x)), approximate="tanh"))
        return x


class TransformerStack(nn.Module):
    """n_layer blocks followed by a final LayerNorm. Input and output: (B, T, d_model)."""

    def __init__(self, d_model: int, n_layer: int, n_head: int):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d_model, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)

        # Initialization as in Hugging Face GPT-2. LayerNorm already starts at weight 1, bias 0.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
                nn.init.zeros_(module.bias)
        # The two projections that write into the residual stream get a smaller std.
        for block in self.blocks:
            for projection in (block.attn.out, block.mlp_out):
                nn.init.normal_(projection.weight, mean=0.0, std=INIT_STD / math.sqrt(2 * n_layer))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)
