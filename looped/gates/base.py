"""The Gate interface. Every gate in this folder subclasses Gate."""

import torch.nn as nn

GATE_BIAS_INIT = 2.0  # z ~ 0.88 at the start, so gated models start close to the ungated one


class Gate(nn.Module):
    """Decides how much of the block's proposal replaces the state.
    The model computes h_new = (1 - z) * h_prev + z * proposal."""

    def __init__(self, d_model: int):
        super().__init__()

    def forward(self, h_prev, proposal, x_emb, step: int):
        """h_prev, proposal, x_emb: (B, T, d). step: loop index, starting at 0.
        Return z with values in [0, 1] and shape (B, T, d) or (B, T, 1), or None for no gate."""
        raise NotImplementedError
