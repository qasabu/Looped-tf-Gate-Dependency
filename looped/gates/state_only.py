"""z = sigmoid(W h_prev + b): the gate depends only on the current state."""

import torch
import torch.nn as nn

from looped.gates.base import GATE_BIAS_INIT, Gate


class StateOnlyGate(Gate):
    def __init__(self, d_model):
        super().__init__(d_model)
        self.linear = nn.Linear(d_model, d_model)
        nn.init.constant_(self.linear.bias, GATE_BIAS_INIT)

    def forward(self, h_prev, proposal, x_emb, step):
        return torch.sigmoid(self.linear(h_prev))
