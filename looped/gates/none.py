"""No gate: h_new = proposal. This is the original model of Fan et al."""

from looped.gates.base import Gate


class NoGate(Gate):
    def forward(self, h_prev, proposal, x_emb, step):
        return None
