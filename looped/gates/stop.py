"""z = sigmoid(MLP([h_prev, proposal])): one value per row that says "this row is still working".

The gate reads the row's state and the block's proposal for it, so it can compare where the
row is with where the block wants to move it. Its output is one value per row, not one per
feature: near 1 the row takes the proposal, near 0 the row is frozen and keeps its answer.
It starts open, so at the start the model behaves almost like the ungated one.

The gate is meant for the stop loss (STOP=, see looped/train.py), which tells it when to
close. Without that loss nothing asks it to close.
"""

import torch
import torch.nn as nn

from looped.gates.base import Gate

OPEN_BIAS = 6.0     # z ~ 0.996 at the start
LOGIT_BOUND = 12.0  # z stays between 6e-6 and 1 - 6e-6, so the stop loss always has a gradient


class StopGate(Gate):
    def __init__(self, d_model):
        super().__init__(d_model)
        self.hidden = nn.Linear(2 * d_model, d_model)
        self.out = nn.Linear(d_model, 1)
        # The output layer starts at zero weights: the gate is the same for every row at first.
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, OPEN_BIAS)

    def forward(self, h_prev, proposal, x_emb, step):
        features = torch.relu(self.hidden(torch.cat([h_prev, proposal], dim=-1)))  # (B, T, d)
        logit = LOGIT_BOUND * torch.tanh(self.out(features) / LOGIT_BOUND)         # (B, T, 1)
        return torch.sigmoid(logit)
