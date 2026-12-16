"""z = sigmoid(W s(k) + b): the gate depends only on the loop index k.

s(k) is a fixed sinusoidal encoding, not a learned table, so loops beyond the ones seen in
training still get a defined input.
"""

import math

import torch
import torch.nn as nn

from looped.gates.base import GATE_BIAS_INIT, Gate


class StepOnlyGate(Gate):
    def __init__(self, d_model):
        super().__init__(d_model)
        assert d_model % 2 == 0, "the sinusoidal encoding needs an even d_model"
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(0, d_model, 2) / d_model)
        self.register_buffer("frequencies", frequencies)
        self.linear = nn.Linear(d_model, d_model)
        nn.init.constant_(self.linear.bias, GATE_BIAS_INIT)

    def forward(self, h_prev, proposal, x_emb, step):
        angles = step * self.frequencies
        s = torch.cat([torch.sin(angles), torch.cos(angles)])  # (d,)
        return torch.sigmoid(self.linear(s)).expand_as(h_prev)  # same gate at every position
