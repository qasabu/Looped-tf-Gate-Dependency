"""The loss at the model's own stop (own_stop_loops): each example is read at the loop where
its gate closes, and the task's loop count is not used."""

import csv

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from looped.evaluate import GATE_CLOSED_EXTRA_LOOPS, evaluate, gate_closed_loops, own_stop_pace
from looped.run import load_config
from looped.model import LoopedTransformer
from looped.tasks import TASKS, Batch
from looped.train import loss_at_own_stop, train

N_LOOPS, VOCAB = 9, 6


def example_batch():
    """Three examples of 2, 4 and 5 bits, laid out like parity: the mask covers '=' and the padding."""
    n_loops = torch.tensor([2, 4, 5])
    x = torch.zeros(3, 7, dtype=torch.long)
    y = torch.randint(0, VOCAB, (3, 7))
    mask = torch.zeros(3, 7, dtype=torch.long)
    for i, n in enumerate(n_loops):
        mask[i, n:] = 1
    return Batch(x, y, mask, n_loops)


def example_gate(closing_loops):
    """(N_LOOPS, 3, 7): the gate of example i is open (1.0) and, from its closing loop on, closed
    (0.1). None: this gate never closes."""
    gate = torch.ones(N_LOOPS, 3, 7)
    for i, loop in enumerate(closing_loops):
        if loop is not None:
            gate[loop - 1:, i] = 0.1
    return gate


def loss_at(logits, batch, loops):
    """Cross-entropy over all mask positions of the batch, reading example i at loop loops[i]."""
    keep = batch.mask == 1
    read = torch.stack([logits[loop - 1, i] for i, loop in enumerate(loops)])
    return F.cross_entropy(read[keep], batch.y[keep])


def test_each_example_is_read_at_the_loop_where_its_gate_closes():
    torch.manual_seed(0)
    batch, logits = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB)
    loss, closed, mean_loop = loss_at_own_stop(logits, example_gate([3, 7, 2]), batch)
    assert torch.equal(loss, loss_at(logits, batch, [3, 7, 2]))
    assert closed == 1.0 and mean_loop == 4.0


def test_an_example_whose_gate_never_closes_is_read_at_the_last_loop():
    torch.manual_seed(0)
    batch, logits = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB)
    loss, closed, mean_loop = loss_at_own_stop(logits, example_gate([3, None, 2]), batch)
    assert torch.equal(loss, loss_at(logits, batch, [3, N_LOOPS, 2]))
    assert abs(closed - 2 / 3) < 1e-6 and mean_loop == 2.5

    # No gate closes, as with the gate `none`: every example is read at the last loop, a fixed budget.
    loss, closed, mean_loop = loss_at_own_stop(logits, example_gate([None, None, None]), batch)
    assert torch.equal(loss, loss_at(logits, batch, [N_LOOPS] * 3))
    assert closed == 0.0 and torch.isnan(mean_loop)


def test_the_tasks_loop_count_is_not_used():
    torch.manual_seed(0)
    batch, logits, gate = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB), example_gate([3, 7, 2])
    other_count = Batch(batch.x, batch.y, batch.mask, torch.tensor([9, 1, 3]))
    assert torch.equal(loss_at_own_stop(logits, gate, batch)[0], loss_at_own_stop(logits, gate, other_count)[0])


def test_only_the_gate_of_the_mask_positions_decides_where_to_read():
    torch.manual_seed(0)
    batch, logits, gate = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB), example_gate([3, 7, 2])
    gate[:, batch.mask == 0] = 0.0   # the input rows are closed from the first loop on
    assert torch.equal(loss_at_own_stop(logits, gate, batch)[0], loss_at(logits, batch, [3, 7, 2]))


def test_the_loss_trains_only_the_read_out_of_the_loop_where_the_gate_closes():
    torch.manual_seed(0)
    batch, logits = example_batch(), torch.randn(N_LOOPS, 3, 7, VOCAB, requires_grad=True)
    loss_at_own_stop(logits, example_gate([3, 7, 2]), batch)[0].backward()
    touched = logits.grad.abs().sum(dim=(2, 3)) > 0          # (N_LOOPS, 3): which loop of which example got a gradient
    expected = torch.zeros(N_LOOPS, 3, dtype=torch.bool)
    expected[2, 0] = expected[6, 1] = expected[1, 2] = True
    assert torch.equal(touched, expected)


def tiny_training(tmp_path, gate="fixed_point", **loss_options):
    """Three training steps (or `steps`) of a tiny parity model with the attention window.
    Returns the rows of its training log and the trained model."""
    torch.manual_seed(0)
    np.random.seed(0)  # the task draws its batches from NumPy
    task = TASKS["parity"]
    model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, d_model=16, n_layer=1, n_head=2, gate=gate, window=2)
    cfg = {**dict(steps=3, batch_size=4, lr=1e-4, max_digits=4, curriculum_interval=1, ema=False), **loss_options}
    train(model, task, cfg, tmp_path, torch.device("cpu"))
    with open(tmp_path / "train_log.csv", newline="") as log_file:
        return list(csv.DictReader(log_file)), model


def test_training_with_own_stop_logs_how_many_gates_closed_and_where(tmp_path):
    rows, _ = tiny_training(tmp_path, own_stop_loops=6)
    assert list(rows[0]) == ["step", "loss", "max_digits", "lr", "grad_norm", "grad_norm_max", "closed", "stop_loop"]
    assert 0.0 <= float(rows[0]["closed"]) <= 1.0


def test_a_gate_that_is_off_in_training_gives_a_fixed_number_of_loops_and_the_weights_of_no_gate(tmp_path):
    rows, watched = tiny_training(tmp_path, gate="fixed_point_at_test", own_stop_loops=6)
    assert float(rows[0]["closed"]) == 0.0                   # no gate closes in training: every example is read at loop 6
    _, ungated = tiny_training(tmp_path, gate="none", own_stop_loops=6)
    for name, weights in ungated.state_dict().items():
        assert torch.equal(weights, watched.state_dict()[name]), name


def test_training_refuses_own_stop_together_with_hold_or_stop(tmp_path):
    with pytest.raises(ValueError):
        tiny_training(tmp_path, own_stop_loops=6, hold_loops=2)
    with pytest.raises(ValueError):
        tiny_training(tmp_path, own_stop_loops=6, stop_loops=2)


def test_the_evaluation_gives_a_model_trained_with_own_stop_more_loops_to_close_its_gate():
    assert gate_closed_loops(40) == 40 + GATE_CLOSED_EXTRA_LOOPS                 # trained with the task's loop count
    # Trained with 30 loops per step on inputs that the task gives at most 20 loops: 1.5 loops where the task counts one.
    assert own_stop_pace(own_stop_loops=30, longest_train_loops=20) == 1.5
    assert gate_closed_loops(40, pace=1.5) == 60 + GATE_CLOSED_EXTRA_LOOPS
    assert own_stop_pace(own_stop_loops=8, longest_train_loops=20) == 1.0        # never fewer loops than without own stop


def test_the_pace_counts_from_the_longest_length_the_training_reached():
    assert load_config("parity", ownstop=30)["eval"]["own_stop_train_digits"] == 20            # a full run reaches max_digits
    assert load_config("parity", steps=4000, ownstop=20)["eval"]["own_stop_train_digits"] == 8  # a short run ends at 8 bits
    assert "own_stop_loops" not in load_config("parity")["eval"]


def test_evaluate_runs_the_extra_loops_only_for_the_gate_closed_rule():
    torch.manual_seed(0)
    task = TASKS["parity"]
    model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, d_model=16, n_layer=1, n_head=2, gate="fixed_point", window=2)
    seen = []
    forward = model.forward
    model.forward = lambda x, n_loops: seen.append(n_loops) or forward(x, n_loops)
    cfg = dict(lengths=[6, 6], paper_test_length=6, n_samples=4, batch_size=4, loop_factor=2.0, converge_eps=1e-3)
    evaluate(model, "parity", cfg, max_train_digits=4, device=torch.device("cpu"))
    evaluate(model, "parity", dict(cfg, own_stop_loops=20), max_train_digits=4, device=torch.device("cpu"))
    # Length 6 has T(n) = 6. Without own stop: max(2 * 6, 6 + 20). With 20 loops for at most 4 bits: pace 5, so 5 * 6 + 20.
    assert seen == [6 + GATE_CLOSED_EXTRA_LOOPS, 5 * 6 + GATE_CLOSED_EXTRA_LOOPS]
    metrics = evaluate(model, "parity", dict(cfg, own_stop_loops=20), max_train_digits=4, device=torch.device("cpu"))
    assert len(metrics["curves"]["6"]["accuracy"]) == 12                         # the curves still show twice T(n) loops
