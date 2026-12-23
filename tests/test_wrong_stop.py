"""The cost of a wrong stop (wrong_stop_cost, with own_stop_loops): a closed gate costs while
the answer is wrong, and the cost has a gradient for the gate only."""

import pytest
import torch
import torch.nn.functional as F

from looped.cli import run_many
from looped.model import LoopedTransformer
from looped.run import load_config, results_root, run
from looped.tasks import TASKS
from looped.train import wrong_stop
from tests.test_loop_cost import hard_gate
from tests.test_own_stop_loss import N_LOOPS, VOCAB, example_batch, loss_at, tiny_training


def random_logits(same_in_every_loop=False):
    torch.manual_seed(0)
    if same_in_every_loop:
        return torch.randn(3, 7, VOCAB).expand(N_LOOPS, -1, -1, -1)
    return torch.randn(N_LOOPS, 3, 7, VOCAB)


def test_an_open_gate_costs_nothing_whatever_the_answer():
    assert wrong_stop(random_logits(), torch.ones(N_LOOPS, 3, 7), example_batch()) == 0.0


def test_a_closed_gate_costs_nothing_once_the_answer_is_right():
    batch = example_batch()
    right = 30.0 * F.one_hot(batch.y, VOCAB).float().expand(N_LOOPS, -1, -1, -1)
    assert wrong_stop(right, torch.zeros(N_LOOPS, 3, 7), batch) < 1e-6
    assert wrong_stop(-right, torch.zeros(N_LOOPS, 3, 7), batch) > 1.0   # the same gates on wrong answers


def test_gates_that_are_closed_in_every_loop_cost_the_mean_answer_loss_of_the_loops():
    batch, logits = example_batch(), random_logits()
    answer_losses = [loss_at(logits, batch, [loop] * 3) for loop in range(1, N_LOOPS + 1)]
    assert torch.allclose(wrong_stop(logits, torch.zeros(N_LOOPS, 3, 7), batch), torch.stack(answer_losses).mean())


def test_the_earlier_a_wrong_stop_the_more_it_costs():
    batch, logits = example_batch(), random_logits(same_in_every_loop=True)
    answer_loss = loss_at(logits, batch, [1, 1, 1])
    early, late = wrong_stop(logits, hard_gate([3, 3, 3]), batch), wrong_stop(logits, hard_gate([7, 7, 7]), batch)
    assert early == pytest.approx(7 / N_LOOPS * answer_loss.item())   # closed in loops 3 to 9: seven of the nine
    assert late == pytest.approx(3 / N_LOOPS * answer_loss.item())


def test_only_the_gate_of_the_mask_positions_counts():
    batch, logits, gate = example_batch(), random_logits(), hard_gate([3, 7, 2])
    expected = wrong_stop(logits, gate, batch)
    gate[:, batch.mask == 0] = 0.0                       # the input rows are closed from the first loop on
    assert wrong_stop(logits, gate, batch) == expected


def test_the_gradient_goes_to_the_gate_only_and_asks_it_to_open():
    batch, logits = example_batch(), random_logits().requires_grad_()
    gate = torch.full((N_LOOPS, 3, 7), 0.5, requires_grad=True)
    wrong_stop(logits, gate, batch).backward()
    in_mask = batch.mask == 1
    assert logits.grad is None                           # the answer is not trained by this term
    assert (gate.grad[:, in_mask] < 0).all()             # a more open gate in any loop lowers the cost
    assert (gate.grad[:, ~in_mask] == 0).all()


def test_the_gradient_reaches_the_block_through_the_fixed_point_gate():
    torch.manual_seed(0)
    task = TASKS["parity"]
    model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, d_model=16, n_layer=1, n_head=2, gate="fixed_point", window=2)
    batch = task.make_batch(4, 1, 4)
    output = model.train()(batch.x, n_loops=6)
    wrong_stop(output.logits, output.gate, batch).backward()
    block_weights = [p for name, p in model.named_parameters() if "read_out" not in name and p.grad is not None]
    assert sum(p.grad.abs().sum() for p in block_weights) > 0


def test_training_with_the_cost_logs_the_answer_loss_and_the_value_of_the_term(tmp_path):
    rows, _ = tiny_training(tmp_path, own_stop_loops=6, wrong_stop_cost=2.0)
    assert list(rows[0])[6:] == ["closed", "stop_loop", "answer_loss", "wrong_stop"]
    for row in rows:
        assert float(row["loss"]) == pytest.approx(float(row["answer_loss"]) + 2.0 * float(row["wrong_stop"]), rel=1e-5)


def test_the_loop_cost_and_the_cost_of_a_wrong_stop_add_up(tmp_path):
    rows, _ = tiny_training(tmp_path, own_stop_loops=6, loop_cost=0.3, wrong_stop_cost=2.0)
    assert list(rows[0])[6:] == ["closed", "stop_loop", "answer_loss", "loops_used", "wrong_stop"]
    for row in rows:
        parts = float(row["answer_loss"]) + 0.3 * float(row["loops_used"]) / 6 + 2.0 * float(row["wrong_stop"])
        assert float(row["loss"]) == pytest.approx(parts, rel=1e-5)


def test_the_cost_changes_the_training_and_no_cost_leaves_it_as_it_was(tmp_path):
    _, plain = tiny_training(tmp_path, own_stop_loops=6)
    _, free = tiny_training(tmp_path, own_stop_loops=6, wrong_stop_cost=0.0)
    _, priced = tiny_training(tmp_path, own_stop_loops=6, wrong_stop_cost=2.0)
    weights = lambda model: torch.cat([p.flatten() for p in model.parameters()])
    assert torch.equal(weights(plain), weights(free))
    assert not torch.equal(weights(plain), weights(priced))


def test_training_refuses_the_cost_without_own_stop_or_without_gate_values(tmp_path):
    with pytest.raises(ValueError, match="needs own_stop_loops"):
        tiny_training(tmp_path, wrong_stop_cost=1.0)
    with pytest.raises(ValueError, match="no gate values during training"):
        tiny_training(tmp_path, gate="fixed_point_at_test", own_stop_loops=6, wrong_stop_cost=1.0)


def test_a_run_refuses_the_cost_if_it_cannot_use_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # a refused run must not write anything
    with pytest.raises(SystemExit, match="needs --ownstop"):
        run("parity", "fixed_point", 0, smoke=True, wrongstop=1.0)
    with pytest.raises(SystemExit, match="--wrongstop trains the model through its gate values"):
        run("parity", "fixed_point_at_test", 0, smoke=True, ownstop=6, wrongstop=1.0)
    assert not list(tmp_path.iterdir())


def test_a_sweep_with_the_cost_leaves_out_the_gates_without_values_in_training(monkeypatch, capsys):
    started = []
    monkeypatch.setattr("looped.cli.run", lambda task, gate, *rest: started.append(gate))
    monkeypatch.setattr("looped.cli.plots.plot_summary", lambda root: [])
    run_many(["parity"], ["fixed_point", "fixed_point_at_test", "none"], 1, None, True, ownstop=6, wrongstop=1.0)
    assert started == ["fixed_point"]
    assert "--wrongstop: leaving out fixed_point_at_test, none" in capsys.readouterr().out


def test_the_cost_is_in_the_config_and_in_the_folder_name():
    from pathlib import Path
    from looped import plots
    assert load_config("parity", ownstop=40, wrongstop=1.0)["train"]["wrong_stop_cost"] == 1.0
    assert load_config("parity", ownstop=40)["train"]["wrong_stop_cost"] == 0.0
    root = results_root(steps=30000, ownstop=40, loopcost=0.02, wrongstop=1.0, window=2, keep=1000)
    assert root.name == "steps_30000_ownstop_40_loopcost_0.02_wrongstop_1_window_2_keep_1000"
    assert results_root(ownstop=40, wrongstop=0.50) == results_root(ownstop=40, wrongstop=0.5)   # one value, one folder
    assert results_root(steps=30000, ownstop=40, loopcost=0.02, window=2).name == "steps_30000_ownstop_40_loopcost_0.02_window_2"
    settings = plots.settings_of(Path("results") / root.name)
    assert plots.loss_setting(settings) == "ownstop 40, loopcost 0.02, wrongstop 1, keep 1000"
