"""The gate `fixed_point` (open while any row of the sequence moves, closed when none does) and the
stopping rule `gate_closed` that reads the answer where a gate closes."""

import torch

from looped.evaluate import first_loop, stopping_rule_accuracies
from looped.gates import build_gate
from looped.gates.fixed_point import THRESHOLD
from looped.model import LoopedTransformer

B, T, D = 3, 6, 16


def state_and_proposal(moving_rows):
    """A state of B sequences and a proposal that moves only the given (sequence, row) pairs,
    each by five times the threshold. Every other row moves by a fifth of the threshold."""
    torch.manual_seed(0)
    h = torch.randn(B, T, D)
    direction = torch.randn(B, T, D)
    direction = direction / direction.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True)
    size = torch.full((B, T, 1), THRESHOLD / 5)
    for sequence, row in moving_rows:
        size[sequence, row] = 5 * THRESHOLD
    return h, h + size * direction


def test_the_gate_is_open_while_one_row_moves_and_closed_when_none_does():
    gate = build_gate("fixed_point", D)
    h, proposal = state_and_proposal(moving_rows=[(0, 4), (2, 0)])
    z = gate(h_prev=h, proposal=proposal, x_emb=torch.zeros_like(h), step=3)
    assert z.shape == (B, T, 1)
    assert (z[0] > 0.99).all() and (z[2] > 0.99).all()   # one moving row keeps the whole sequence open
    assert (z[1] < 0.05).all()                           # no row moves: closed, and the other sequences do not matter
    assert (z == z[:, :1]).all()                         # all rows of a sequence get the same value


def test_the_gate_is_open_in_the_first_loop():
    gate = build_gate("fixed_point", D)
    h = torch.zeros(B, T, D)                             # the state before the first loop
    z = gate(h_prev=h, proposal=torch.randn(B, T, D), x_emb=h, step=0)
    assert (z == 1).all()


def test_fixed_point_at_test_does_nothing_in_training_and_is_the_gate_fixed_point_in_evaluation():
    gate, always_on = build_gate("fixed_point_at_test", D), build_gate("fixed_point", D)
    h, proposal = state_and_proposal(moving_rows=[(0, 4), (2, 0)])
    assert gate.train()(h_prev=h, proposal=proposal, x_emb=torch.zeros_like(h), step=3) is None
    z = gate.eval()(h_prev=h, proposal=proposal, x_emb=torch.zeros_like(h), step=3)
    assert torch.equal(z, always_on(h_prev=h, proposal=proposal, x_emb=torch.zeros_like(h), step=3))


def test_the_gate_has_no_weights_so_it_fits_a_model_trained_without_a_gate():
    settings = dict(vocab_size=6, embedding="onehot_linear", d_model=D, n_layer=1, n_head=2)
    without = LoopedTransformer(gate="none", **settings)
    with_gate = LoopedTransformer(gate="fixed_point", **settings)
    with_gate.load_state_dict(without.state_dict())      # fails if the keys differ


def example_result(n_loops=6, rule_loops=6):
    """Three examples: the gate of example 0 closes at loop 3, of example 1 at loop 5, of example 2 never."""
    gate = torch.ones(n_loops, 3)
    gate[2:, 0] = 0.01
    gate[4:, 1] = 0.3
    return {"correct": torch.zeros(n_loops, 3, dtype=torch.bool), "gate": gate, "oracle_loops": 1, "rule_loops": rule_loops,
            "confidence_loss": torch.zeros(n_loops, 3), "update": torch.ones(n_loops, 3)}


def test_gate_closed_reads_each_example_where_its_gate_closes():
    result = example_result()
    stop, closed = first_loop(result["gate"] < 0.5)
    assert stop.tolist() == [2, 4, 5] and closed.tolist() == [True, True, False]

    result["correct"][2, 0] = result["correct"][4, 1] = True  # right only in the loop where the gate closes
    assert abs(stopping_rule_accuracies(result, converge_eps=1e-3)["gate_closed"] - 2 / 3) < 1e-6
    result["correct"] = ~result["correct"]                     # right in every other loop
    assert stopping_rule_accuracies(result, converge_eps=1e-3)["gate_closed"] == 0.0


def test_an_example_whose_gate_never_closes_counts_as_wrong():
    result = example_result()
    result["correct"][:] = True                               # every example is right in every loop
    accuracies = stopping_rule_accuracies(result, converge_eps=1e-3)
    assert abs(accuracies["gate_closed"] - 2 / 3) < 1e-6      # example 2 never says "finished"
    assert accuracies["oracle"] == accuracies["converged"] == 1.0


def test_only_gate_closed_looks_at_the_loops_after_rule_loops():
    result = example_result(rule_loops=4)                     # the gate of example 1 closes after the other rules stop looking
    result["correct"][2, 0] = result["correct"][4, 1] = True
    result["correct"][3, :] = True                            # loop 4 is the last loop the other rules see
    accuracies = stopping_rule_accuracies(result, converge_eps=1e-3)
    assert abs(accuracies["gate_closed"] - 2 / 3) < 1e-6
    assert accuracies["converged"] == 1.0                     # never converged: read at loop 4, not at loop 6
