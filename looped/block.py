"""GPT-2-style transformer stack in plain PyTorch, without positional encoding.

This rebuilds Hugging Face's GPT2Model exactly as Fan et al. use it (their
`forward_no_position`): pre-LayerNorm blocks with causal attention, then a final
LayerNorm. The final LayerNorm is part of the stack, so it runs on every loop.
tests/test_block_matches_gpt2.py checks the outputs against Hugging Face GPT-2.

Two additions that are off by default (see CausalSelfAttention): `window` limits how far
attention reaches, and `attention="nearest"` lets a row read the nearest row before it that
matches. Without them the stack is exactly the one described above.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYER_NORM_EPS = 1e-5
INIT_STD = 0.02


def nearest_match(scores):
    """Attention weights with which a row reads the nearest row before it that matches.

    scores: (..., T, T), finite. scores[..., i, j] says how well row j matches what row i looks
    for; row j matches with the probability p = sigmoid(score). Row i asks the rows before it
    one after another, the nearest first, and reads the first one that matches:

        weight[i, j] = p[i, j] * product of (1 - p[i, k]) over the rows k between j and i

    Returns the weights, (..., T, T), which are zero for j >= i, and for every row the weight
    that is left when no row before it matches, (..., T). For every row the two sum to 1. The
    order of the rows is used, but no position number, no distance and no length. This is the
    geometric attention of the Neural Data Router (Csordas et al., arXiv 2110.07732) in one
    direction, also known as stick-breaking attention (Tan et al., arXiv 2410.17980)."""
    T = scores.shape[-1]
    before = torch.ones(T, T, dtype=torch.bool, device=scores.device).tril(-1)  # [i, j]: row j is before row i
    scores = scores.masked_fill(~before, float("-inf"))  # row i asks only the rows before it: no other row matches
    yes = F.logsigmoid(scores)                           # log p
    no = F.logsigmoid(-scores)                           # log (1 - p)
    passed = no.cumsum(dim=-1)                           # the log of the product of (1 - p) over the columns up to j
    no_match = passed[..., -1:]                          # ... and over all rows before row i: none of them matches
    # The product over the rows between j and i is the product over all rows divided by the one up to j.
    weights = (yes + no_match - passed).exp()
    return weights, no_match.squeeze(-1).exp()


class CausalSelfAttention(nn.Module):
    """Causal attention. Without `window` and `attention`, row i reads all rows up to i, as in
    the paper.

    With `window` = w (not in the paper), row i reads only itself and the w - 1 rows before it,
    so information moves at most w - 1 rows per loop. Rows before the start of the sequence
    are replaced by one learned vector, `empty`: every row reads exactly w rows, and the first
    rows can tell that nothing comes before them.

    With `attention` = "nearest" (not in the paper either), each head of row i reads the nearest
    row before it that matches (see nearest_match). Whether row j matches is learned: the
    probability is sigmoid(query of row i * key of row j / sqrt(head_dim)), from the content of
    the two rows. The distance is not fixed: a row can read a row far away in one loop if the
    rows between do not match, and if every row matches it reads exactly the row before it. A row
    does not read itself here (its own state reaches it through the residual connection), and
    when no row matches it reads the learned vector `empty`."""

    def __init__(self, d_model: int, n_head: int, window: int | None = None, attention: str | None = None):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        assert window is None or window >= 1, "window counts the row itself, so it is at least 1"
        assert attention in (None, "nearest"), f"unknown attention '{attention}'"
        assert not (window and attention), "window and attention='nearest' are two ways to choose the rows: use one"
        self.n_head = n_head
        self.window = window
        self.attention = attention
        self.qkv = nn.Linear(d_model, 3 * d_model)  # query, key and value in one layer
        self.out = nn.Linear(d_model, d_model)
        if window or attention:
            self.empty = nn.Parameter(torch.randn(d_model) * INIT_STD)

    def heads(self, t):
        """(B, T, d) -> (B, n_head, T, head_dim)"""
        return t.view(t.shape[0], t.shape[1], self.n_head, -1).transpose(1, 2)

    def forward(self, x):
        B, T, d = x.shape
        if self.attention == "nearest":
            q, k, v = (self.heads(t) for t in self.qkv(x).split(d, dim=-1))
            scores = (q / math.sqrt(q.shape[-1])) @ k.transpose(-1, -2)         # (B, n_head, T, T); scale as below
            weights, no_match = nearest_match(scores)                            # (B, n_head, T, T), (B, n_head, T)
            v_empty = self.qkv(self.empty)[2 * d:].view(self.n_head, 1, -1)      # the value of the empty row
            y = weights @ v + no_match[..., None] * v_empty
        elif self.window is None:
            q, k, v = (self.heads(t) for t in self.qkv(x).split(d, dim=-1))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # scale 1/sqrt(head_dim)
        else:
            before = self.window - 1
            # The rows that can be read: `before` copies of the empty row, then the sequence.
            source = torch.cat([self.empty.expand(B, before, d), x], dim=1)       # (B, before + T, d)
            q, k, v = (self.heads(t) for t in self.qkv(source).split(d, dim=-1))
            rows = torch.arange(T, device=x.device)[:, None]
            columns = torch.arange(before + T, device=x.device)[None, :]
            # Row i of the sequence is column i + before of the source: it reads columns i ... i + before.
            reach = (columns >= rows) & (columns <= rows + before)                # (T, before + T)
            y = F.scaled_dot_product_attention(q[:, :, before:], k, v, attn_mask=reach)
        return self.out(y.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, window: int | None = None, attention: str | None = None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.attn = CausalSelfAttention(d_model, n_head, window, attention)
        self.ln_2 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.mlp_in = nn.Linear(d_model, 4 * d_model)
        self.mlp_out = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp_out(F.gelu(self.mlp_in(self.ln_2(x)), approximate="tanh"))
        return x


class TransformerStack(nn.Module):
    """n_layer blocks followed by a final LayerNorm. Input and output: (B, T, d_model)."""

    def __init__(self, d_model: int, n_layer: int, n_head: int, window: int | None = None,
                 attention: str | None = None):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d_model, n_head, window, attention) for _ in range(n_layer))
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
