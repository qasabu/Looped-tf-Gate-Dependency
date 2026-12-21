"""z = 1 while any row of the sequence still moves, z = 0 once the state is a fixed point of the
block: no row moves any more.

In every loop the gate measures, for each row, how far the block wants to move it:
    update = |proposal - h_prev| / |h_prev|
It takes the largest update of the sequence and compares it with a threshold:
    z = sigmoid((largest update - THRESHOLD) / WIDTH)
All rows of a sequence get the same z. While some row still moves by more than the threshold,
z is about 1 and every row takes its proposal. When no row does, z is about 0 and the whole
state is frozen. A frozen state gives the same proposal again, so the gate stays closed.

Why all rows: a state in which no row changes never changes again, because the next state
depends only on the current one. One row alone cannot tell this: it can stand still while a
change is still on its way from other rows.

The gate has no weights. The block learns to work with it: to move by more than the threshold
while it computes, and to rest when it has finished. The sigmoid, in place of a hard step,
lets the gradient reach the block through the gate.

The closed gate is the model's own "finished" signal; the stopping rule `gate_closed` of
looped/evaluate.py reads the answer there, and so does the training loss with own_stop_loops
(looped/train.py).

Stopping a looped transformer when the largest relative change of its state falls below 0.1
is the halting rule of Movahedi et al., "Fixed-Point Reasoners: Stable and Adaptive Deep Looped
Transformers" (arXiv 2606.18206). Their update has a damping factor of the same form as z here.
"""

import torch

from looped.gates.base import Gate

THRESHOLD = 0.1  # a row moves if its relative update is above this
WIDTH = 0.02     # softness of the step: z goes from 0.92 to 0.08 between updates of 0.15 and 0.05


class FixedPointGate(Gate):
    def forward(self, h_prev, proposal, x_emb, step):
        # In the first loop h_prev is zero, so the update is very large and the gate is open.
        update = (proposal - h_prev).norm(dim=-1) / (h_prev.norm(dim=-1) + 1e-6)  # (B, T)
        largest = update.max(dim=1).values                                        # (B,)
        z = torch.sigmoid((largest - THRESHOLD) / WIDTH)
        return z[:, None, None].expand(-1, h_prev.shape[1], 1)                    # (B, T, 1)
