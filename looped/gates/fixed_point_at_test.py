"""The gate `fixed_point`, switched on only after training.

During training this gate does nothing: it returns None, so h_new = proposal as with the gate
`none`, and it never reports "closed". No gate freezes the state, so the block has to bring
its state to rest by itself. In evaluation it is the gate `fixed_point` (see fixed_point.py): it closes when
no row of the sequence moves any more, and the stopping rule `gate_closed` reads the answer there.

It is made for own_stop_loops (OWNSTOP=K). In training no gate closes, so the loss reads every
example at loop K: a fixed number of loops for every input, with no loop count from the task.
After training the gate shows where the model has come to rest.

The gate has no weights, so a model trained with it has exactly the weights it would have
with the gate `none`. Compare with `fixed_point`, which also acts during training.
"""

from looped.gates.fixed_point import FixedPointGate


class FixedPointAtTestGate(FixedPointGate):
    def forward(self, h_prev, proposal, x_emb, step):
        if self.training:
            return None
        return super().forward(h_prev, proposal, x_emb, step)
