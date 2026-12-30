"""GPT-2-style transformer stack in plain PyTorch, without positional encoding.

This rebuilds Hugging Face's GPT2Model exactly as Fan et al. use it (their
`forward_no_position`): pre-LayerNorm blocks with causal attention, then a final
LayerNorm. The final LayerNorm is part of the stack, so it runs on every loop.
tests/test_block_matches_gpt2.py checks the outputs against Hugging Face GPT-2.

One addition that is off by default: `window` limits how far attention reaches, either a
fixed number of rows or a window that the model learns (see CausalSelfAttention). Without it
the stack is exactly the one described above.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYER_NORM_EPS = 1e-5
INIT_STD = 0.02
# Learned window (window = "learn<W>"). Its width starts at W rows and its edge at this softness:
# the row just past the edge has its attention score lowered by about 2 nats, the next by about 6.
LEARNED_SOFTNESS_INIT = 0.25
# The width is 1 + exp(WIDTH_SPEED * raw). With lr 1e-4, one AdamW step changes raw by at most
# about 1e-4, so without this factor the width could change by only a few rows in a full run.
WIDTH_SPEED = 10.0


def parse_window(value) -> int | str | None:
    """The window option: None or "" (no window), a number of rows (2 or "2"), or "learn" /
    "learn<W>" for a learned window that starts at W rows ("learn" = "learn2")."""
    if value is None or value == "":
        return None
    if isinstance(value, int) or str(value).isdigit():
        if int(value) < 1:
            raise ValueError("window counts the row itself, so it is at least 1")
        return int(value)
    start = str(value).removeprefix("learn")
    if start == str(value) or not (start == "" or (start.isdigit() and int(start) >= 1)):
        raise ValueError(f"window must be a number of rows, or learn / learn<W>, not '{value}'")
    return f"learn{start or 2}"


class CausalSelfAttention(nn.Module):
    """Causal attention. Without `window`, row i reads all rows up to i, as in the paper.

    With `window` = w (not in the paper), row i reads only itself and the w - 1 rows before it,
    so information moves at most w - 1 rows per loop. Rows before the start of the sequence
    are replaced by one learned vector, `empty`: every row reads exactly w rows, and the first
    rows can tell that nothing comes before them.

    With `window` = "learn<W>" (not in the paper either), each head learns its own window. The
    score of row i for row j, at distance d = i - j, gets the term
        log sigmoid((width - 0.5 - d) / softness),
    about 0 inside the window and falling by 1/softness per row outside it. Both width (>= 1
    row) and softness are learned per head, so a head can end up with a hard window (small
    softness), a soft decay with distance (large softness) or no limit at all (large width).
    One `empty` row stands at distance i + 1 from row i, just before the start of the
    sequence; with width 2 and a hard edge this is exactly window 2. The width starts at W."""

    def __init__(self, d_model: int, n_head: int, window: int | str | None = None):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        window = parse_window(window)
        self.n_head = n_head
        self.learned = isinstance(window, str)
        self.window = None if self.learned else window
        self.qkv = nn.Linear(d_model, 3 * d_model)  # query, key and value in one layer
        self.out = nn.Linear(d_model, d_model)
        if window:
            self.empty = nn.Parameter(torch.randn(d_model) * INIT_STD)
        if self.learned:
            start = int(window.removeprefix("learn"))
            # width = 1 + exp(WIDTH_SPEED * width_raw); start = 1 is the limit width_raw -> -inf.
            raw = math.log(max(start - 1, 0.05)) / WIDTH_SPEED
            self.width_raw = nn.Parameter(torch.full((n_head,), raw))
            self.log_softness = nn.Parameter(torch.full((n_head,), math.log(LEARNED_SOFTNESS_INIT)))

    def width(self):
        """(n_head,) the learned window width in rows, the row itself included."""
        return 1 + torch.exp(WIDTH_SPEED * self.width_raw)

    def softness(self):
        """(n_head,) the learned softness of the window's edge, in rows."""
        return torch.exp(self.log_softness)

    def heads(self, t):
        """(B, T, d) -> (B, n_head, T, head_dim)"""
        return t.view(t.shape[0], t.shape[1], self.n_head, -1).transpose(1, 2)

    def forward(self, x):
        B, T, d = x.shape
        if self.learned:
            source = torch.cat([self.empty.expand(B, 1, d), x], dim=1)              # (B, 1 + T, d)
            q, k, v = (self.heads(t) for t in self.qkv(source).split(d, dim=-1))
            # Row i of the sequence is column i + 1 of the source; column c is at distance i + 1 - c.
            distance = (torch.arange(T, device=x.device)[:, None] + 1
                        - torch.arange(1 + T, device=x.device)[None, :]).float()   # (T, 1 + T)
            width, softness = self.width()[:, None, None], self.softness()[:, None, None]
            bias = F.logsigmoid((width - 0.5 - distance) / softness)              # (n_head, T, 1 + T)
            bias = bias.masked_fill(distance < 0, float("-inf"))                    # causal
            y = F.scaled_dot_product_attention(q[:, :, 1:], k, v, attn_mask=bias.to(q.dtype))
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
    def __init__(self, d_model: int, n_head: int, window: int | str | None = None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.attn = CausalSelfAttention(d_model, n_head, window)
        self.ln_2 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.mlp_in = nn.Linear(d_model, 4 * d_model)
        self.mlp_out = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp_out(F.gelu(self.mlp_in(self.ln_2(x)), approximate="tanh"))
        return x


class TransformerStack(nn.Module):
    """n_layer blocks followed by a final LayerNorm. Input and output: (B, T, d_model)."""

    def __init__(self, d_model: int, n_layer: int, n_head: int, window: int | str | None = None):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d_model, n_head, window) for _ in range(n_layer))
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

    def learned_window(self) -> list | None:
        """With a learned window: for each layer, the width and softness of each head, in rows.
        None otherwise."""
        if not self.blocks[0].attn.learned:
            return None
        return [{"width": block.attn.width().tolist(), "softness": block.attn.softness().tolist()}
                for block in self.blocks]
