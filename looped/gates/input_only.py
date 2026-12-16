"""z = sigmoid(W x_emb + b): the gate depends only on the input, so it is the same in every loop."""

import torch
import torch.nn as nn

from looped.gates.base import GATE_BIAS_INIT, Gate


class InputOnlyGate(Gate):
    def __init__(self, d_model):
        super().__init__(d_model)
        self.linear = nn.Linear(d_model, d_model)
        nn.init.constant_(self.linear.bias, GATE_BIAS_INIT)

    def forward(self, h_prev, proposal, x_emb, step):
        return torch.sigmoid(self.linear(x_emb))
