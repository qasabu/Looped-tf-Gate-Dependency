"""LoopedTransformer: embedding, loop with input injection and a gate, read-out.

With the gate "none" this is exactly the model of Fan et al. A gate only decides how much of
the stack's proposal replaces the state; the update rule itself is fixed here.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped.block import TransformerStack
from looped.gates import build_gate


@dataclass
class LoopOutput:
    logits: torch.Tensor  # (n_loops, B, T, V) read-out after every loop
    update: torch.Tensor  # (n_loops, B, T)    relative size of the state change; NaN at loop 0
    gate: torch.Tensor    # (n_loops, B, T)    mean gate value over features; 1.0 without a gate.
    #                                           It keeps its gradient for the optional stop loss.
    state: torch.Tensor | None = None  # (B, T, d_model) the state h after the last loop


class LoopedTransformer(nn.Module):
    def __init__(self, vocab_size: int, embedding: str, d_model: int, n_layer: int, n_head: int, gate: str,
                 window: int | None = None):
        super().__init__()
        assert embedding in ("onehot_linear", "table"), f"unknown embedding '{embedding}'"
        self.vocab_size = vocab_size
        self.embedding = embedding
        # The embedding and the read-out keep PyTorch's default initialization, as in the original.
        if embedding == "onehot_linear":
            self.read_in = nn.Linear(vocab_size, d_model)
        else:
            self.read_in = nn.Embedding(vocab_size, d_model)
        self.stack = TransformerStack(d_model, n_layer, n_head, window)  # window: see looped/block.py
        self.gate = build_gate(gate, d_model)
        self.read_out = nn.Linear(d_model, vocab_size)

    def embed(self, x):
        if self.embedding == "onehot_linear":
            return self.read_in(F.one_hot(x, self.vocab_size).float())
        return self.read_in(x)

    def forward(self, x, n_loops: int, h0=None, first_loop: int = 0) -> LoopOutput:
        """x: (B, T) tokens. Runs n_loops loops and returns the read-out of every loop.
        h0 and first_loop continue from a state that earlier loops reached: h0 is the state
        after first_loop loops (None: start at loop 0 with h = 0, as in the paper). The progress
        loss of train.py uses this; the loops themselves are the same."""
        e = self.embed(x)
        h = torch.zeros_like(e) if h0 is None else h0
        logits, update, gate = [], [], []
        for k in range(first_loop, first_loop + n_loops):
            proposal = self.stack(h + e)  # input injection; includes the final LayerNorm
            z = self.gate(h_prev=h, proposal=proposal, x_emb=e, step=k)
            h_new = proposal if z is None else (1 - z) * h + z * proposal

            logits.append(self.read_out(h_new))
            if z is None:
                gate.append(torch.ones(h.shape[:2], device=h.device))
            else:
                gate.append(z.mean(dim=-1).expand(h.shape[:2]))
            with torch.no_grad():  # the update size is a diagnostic and is never trained on
                if k == 0:  # h is zero, so the relative update is undefined
                    update.append(torch.full(h.shape[:2], float("nan"), device=h.device))
                else:
                    update.append((h_new - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6))
            h = h_new
        return LoopOutput(torch.stack(logits), torch.stack(update), torch.stack(gate), h)
