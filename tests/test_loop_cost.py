"""The loop cost (loop_cost, with own_stop_loops): every loop before the model's own stop costs
a little, counted from the gate values so that the count has a gradient."""

import pytest
import torch

from looped.cli import run_many
from looped.run import gate_acts_in_training, load_config, results_root, run
from looped.train import loops_used
from tests.test_own_stop_loss import N_LOOPS, example_batch, example_gate, tiny_training


def hard_gate(closing_loops):
    """As example_gate, but fully closed (0.0) from the closing loop on."""
    return (example_gate(closing_loops) == 1.0).float()


def test_for_a_gate_that_is_open_and_then_closed_the_loops_used_are_the_open_loops():
    used = loops_used(hard_gate([3, 7, None]), example_batch())
    assert used.tolist() == [2.0, 6.0, float(N_LOOPS)]   # closing in loop 3 = two open loops; never closing = all loops


def test_a_gate_that_opens_again_after_it_closed_adds_no_loops():
    gate = hard_gate([3, 7, 2])
    gate[5:, 0] = 1.0                                     # example 0 is open again from loop 6 on
    assert loops_used(gate, example_batch()).tolist() == [2.0, 6.0, 1.0]


def test_only_the_gate_of_the_mask_positions_counts():
    batch, gate = example_batch(), hard_gate([3, 7, 2])
    gate[:, batch.mask == 0] = 0.0                        # the input rows are closed from the first loop on
    assert loops_used(gate, batch).tolist() == [2.0, 6.0, 1.0]


def test_the_loops_used_have_a_gradient_that_asks_every_running_loop_to_close():
    gate = torch.full((N_LOOPS, 3, 7), 0.9, requires_grad=True)
    loops_used(gate, example_batch()).sum().backward()
    in_mask = example_batch().mask == 1
    assert (gate.grad[:, in_mask] > 0).all()              # a lower gate value in any loop means fewer loops used
    assert (gate.grad[:, ~in_mask] == 0).all()
    assert gate.grad[0, in_mask].min() > gate.grad[-1, in_mask].max()   # an early loop holds back all loops after it


def test_training_with_a_loop_cost_logs_the_answer_loss_and_the_loops_used(tmp_path):
    rows, _ = tiny_training(tmp_path, own_stop_loops=6, loop_cost=0.3)
    assert list(rows[0]) == ["step", "loss", "max_digits", "lr", "closed", "stop_loop", "answer_loss", "loops_used"]
    for row in rows:
        assert 0.0 <= float(row["loops_used"]) <= 6.0
        # The cost is the share of the 6 loops that were used, times loop_cost.
        assert float(row["loss"]) == pytest.approx(float(row["answer_loss"]) + 0.3 * float(row["loops_used"]) / 6, rel=1e-5)


def test_the_loop_cost_changes_the_training_and_no_loop_cost_leaves_it_as_it_was(tmp_path):
    _, plain = tiny_training(tmp_path, own_stop_loops=6)
    _, free = tiny_training(tmp_path, own_stop_loops=6, loop_cost=0.0)
    _, priced = tiny_training(tmp_path, own_stop_loops=6, loop_cost=0.3)
    weights = lambda model: torch.cat([p.flatten() for p in model.parameters()])
    assert torch.equal(weights(plain), weights(free))
    assert not torch.equal(weights(plain), weights(priced))


def test_training_refuses_a_loop_cost_without_own_stop_or_without_gate_values(tmp_path):
    with pytest.raises(ValueError, match="needs own_stop_loops"):
        tiny_training(tmp_path, loop_cost=0.3)
    with pytest.raises(ValueError, match="no gate values during training"):
        tiny_training(tmp_path, gate="fixed_point_at_test", own_stop_loops=6, loop_cost=0.3)
    with pytest.raises(ValueError, match="no gate values during training"):
        tiny_training(tmp_path, gate="none", own_stop_loops=6, loop_cost=0.3)


def test_which_gates_act_in_training():
    acting = {gate: gate_acts_in_training(gate) for gate in ("none", "fixed_point_at_test", "fixed_point", "state_only", "stop")}
    assert acting == {"none": False, "fixed_point_at_test": False, "fixed_point": True, "state_only": True, "stop": True}


def test_a_run_refuses_a_loop_cost_it_cannot_use(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # a refused run must not write anything
    with pytest.raises(SystemExit, match="needs --ownstop"):
        run("parity", "fixed_point", 0, smoke=True, loopcost=0.02)
    with pytest.raises(SystemExit, match="gives none during training"):
        run("parity", "fixed_point_at_test", 0, smoke=True, ownstop=6, loopcost=0.02)
    assert not list(tmp_path.iterdir())


def test_a_sweep_with_a_loop_cost_leaves_out_the_gates_without_values_in_training(monkeypatch, capsys):
    started = []
    monkeypatch.setattr("looped.cli.run", lambda task, gate, *rest: started.append(gate))
    monkeypatch.setattr("looped.cli.plots.plot_summary", lambda root: [])
    run_many(["parity"], ["fixed_point", "fixed_point_at_test", "none", "state_only"], 1, None, True, ownstop=6, loopcost=0.02)
    assert started == ["fixed_point", "state_only"]
    assert "leaving out fixed_point_at_test, none" in capsys.readouterr().out


def test_the_loop_cost_is_in_the_config_and_in_the_folder_name():
    assert load_config("parity", ownstop=40, loopcost=0.02)["train"]["loop_cost"] == 0.02
    assert load_config("parity", ownstop=40)["train"]["loop_cost"] == 0.0
    assert results_root(steps=30000, ownstop=40, loopcost=0.02, window=2).name == "steps_30000_ownstop_40_loopcost_0.02_window_2"
    assert results_root(ownstop=40, loopcost=0.020) == results_root(ownstop=40, loopcost=0.02)   # one value, one folder
    assert results_root(steps=30000, ownstop=40, window=2).name == "steps_30000_ownstop_40_window_2"


def test_the_figures_name_the_loop_cost_as_part_of_the_loss_setting():
    from pathlib import Path
    from looped import plots
    settings = plots.settings_of(Path("results/steps_30000_ownstop_40_loopcost_0.02_window_2"))
    assert settings == {"steps": "30000", "ownstop": "40", "loopcost": "0.02", "window": "2"}
    assert plots.loss_setting(settings) == "ownstop 40, loopcost 0.02"
