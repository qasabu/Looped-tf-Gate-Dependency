"""z = sigmoid(W_h h_prev + W_x x_emb + b): the gate depends on the current state and the input."""

import torch
import torch.nn as nn

from looped.gates.base import GATE_BIAS_INIT, Gate


class StateInputGate(Gate):
    def __init__(self, d_model):
        super().__init__(d_model)
        self.from_state = nn.Linear(d_model, d_model, bias=False)
        self.from_input = nn.Linear(d_model, d_model)  # carries the shared bias b
        nn.init.constant_(self.from_input.bias, GATE_BIAS_INIT)

    def forward(self, h_prev, proposal, x_emb, step):
        return torch.sigmoid(self.from_state(h_prev) + self.from_input(x_emb))
