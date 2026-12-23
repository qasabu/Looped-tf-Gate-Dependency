"""KEEP (keep_every): the model is saved and checked during the training, and the run ends with
the best checked model. And how the figures draw several seeds."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from looped import plots
from looped.evaluate import check_accuracy
from looped.model import LoopedTransformer
from looped.run import load_config, results_root, run
from looped.tasks import TASKS
from looped.train import train

CPU = torch.device("cpu")
EVAL_CFG = dict(batch_size=64, loop_factor=2.0, converge_eps=1e-3, own_stop_loops=6, own_stop_train_digits=4)


def tiny_model(gate="fixed_point"):
    torch.manual_seed(0)
    np.random.seed(0)  # the task draws its batches from NumPy
    task = TASKS["parity"]
    return LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, d_model=16, n_layer=1, n_head=2, gate=gate, window=2)


def tiny_cfg(**options):
    """Seven steps; with keep_every=3 the checks come after the steps 3, 6 and 7 (the last one)."""
    return {**dict(steps=7, batch_size=4, lr=1e-2, max_digits=4, curriculum_interval=1, ema=False, own_stop_loops=6), **options}


def training_with_checks(tmp_path, accuracies):
    """A tiny training whose check returns the given accuracies one after another. Returns what
    train() returns, the model, and the weights the model had at each check."""
    model, seen = tiny_model(), []

    def check(checked):
        seen.append({name: weights.clone() for name, weights in checked.state_dict().items()})
        return accuracies[len(seen) - 1]

    kept = train(model, TASKS["parity"], tiny_cfg(keep_every=3), tmp_path, CPU, check)
    return kept, model, seen


def same_weights(model, weights) -> bool:
    return all(torch.equal(value, weights[name]) for name, value in model.state_dict().items())


def test_the_run_ends_with_the_model_of_the_best_check_and_not_with_the_last_one(tmp_path):
    kept, model, seen = training_with_checks(tmp_path, [1.0, 1.0, 0.5])      # the model breaks after step 6
    assert kept == {"kept_step": 6, "check_accuracy": 1.0, "last_check_accuracy": 0.5}   # the latest of the two best
    assert same_weights(model, seen[1]) and not same_weights(model, seen[2])
    with open(tmp_path / "checks.csv", newline="") as checks_file:
        assert list(csv.reader(checks_file)) == [["step", "accuracy"], ["3", "1.0000"], ["6", "1.0000"], ["7", "0.5000"]]
    # Every checked model is on disk, also the broken last one.
    assert sorted(path.name for path in (tmp_path / "checkpoints").iterdir()) == ["step_3.pt", "step_6.pt", "step_7.pt"]
    assert same_weights(model, torch.load(tmp_path / "checkpoints" / "step_6.pt"))


def test_a_run_that_does_not_break_ends_with_its_last_model(tmp_path):
    kept, model, seen = training_with_checks(tmp_path, [0.2, 0.9, 0.9])
    assert kept == {"kept_step": 7, "check_accuracy": 0.9, "last_check_accuracy": 0.9}
    assert same_weights(model, seen[2])


@pytest.mark.parametrize("gate, ema", [("fixed_point", False), ("fixed_point", True),
                                       ("fixed_point_at_test", False)])   # this gate differs between training and evaluation
def test_the_checks_do_not_change_the_training(tmp_path, gate, ema):
    plain = tiny_model(gate)
    train(plain, TASKS["parity"], tiny_cfg(ema=ema), tmp_path, CPU)
    checked = tiny_model(gate)
    train(checked, TASKS["parity"], tiny_cfg(ema=ema, keep_every=3), tmp_path, CPU,
          check=lambda model: check_accuracy(model, "parity", EVAL_CFG, 4, "gate_closed", CPU))
    # The model saved after the last step is the model that the training without checks returns.
    assert same_weights(plain, torch.load(tmp_path / "checkpoints" / "step_7.pt"))


def test_keep_needs_a_check(tmp_path):
    with pytest.raises(ValueError, match="needs a check"):
        train(tiny_model(), TASKS["parity"], tiny_cfg(keep_every=3), tmp_path, CPU)


def test_the_check_uses_the_same_inputs_every_time_and_leaves_no_trace():
    model = tiny_model().train()
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    first = check_accuracy(model, "parity", EVAL_CFG, 4, "gate_closed", CPU)
    assert np.array_equal(np.random.get_state()[1], before)       # the training's next batch is the same as without the check
    assert model.training                                          # and the model is in training mode again
    np.random.seed(6)
    assert check_accuracy(model, "parity", EVAL_CFG, 4, "gate_closed", CPU) == first
    assert 0.0 <= first <= 1.0


def test_keep_is_in_the_config_and_in_the_folder_name():
    assert load_config("parity", keep=1000)["train"]["keep_every"] == 1000
    assert load_config("parity")["train"]["keep_every"] == 0
    assert results_root(keep=500).name == "keep_500"
    name = results_root(steps=30000, ownstop=40, loopcost=0.02, window=2, keep=1000).name
    assert name == "steps_30000_ownstop_40_loopcost_0.02_window_2_keep_1000"
    assert plots.settings_of(Path("results/keep_500")) == {"keep": "500"}
    # In compare_all.png a run with KEEP is a line of its own, next to the same run without it.
    assert plots.loss_setting(plots.settings_of(Path("results") / name)) == "ownstop 40, loopcost 0.02, keep 1000"


def test_a_whole_run_with_keep_writes_the_kept_model_and_says_which_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metrics = run("parity", "fixed_point", 0, smoke=True, ownstop=6, window=2, keep=20)   # 50 steps: checks after 20, 40, 50
    run_dir = tmp_path / "results_smoke" / "parity" / "fixed_point" / "seed0"
    assert metrics["kept_step"] in (20, 40, 50)
    assert json.loads((run_dir / "metrics.json").read_text())["kept_step"] == metrics["kept_step"]
    with open(run_dir / "checks.csv", newline="") as checks_file:
        checks = list(csv.DictReader(checks_file))
    assert [row["step"] for row in checks] == ["20", "40", "50"]
    assert metrics["check_accuracy"] == max(float(row["accuracy"]) for row in checks)
    kept = torch.load(run_dir / "checkpoints" / f"step_{metrics['kept_step']}.pt")
    assert all(torch.equal(weights, kept[name]) for name, weights in torch.load(run_dir / "model.pt").items())
    assert (run_dir.parent.parent / "compare.png").exists()


# ---------------------------------------------------------------- the figures

def test_few_seeds_are_one_line_each_and_many_seeds_are_a_mean_with_a_band():
    x, low, high = [1, 2, 3], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    fig, (one, few, many) = plots.plt.subplots(1, 3)
    plots.draw_seeds(one, x, [low], "black", "-")
    plots.draw_seeds(few, x, [low, high], "black", "-")
    plots.draw_seeds(many, x, [low, high] * 3, "black", "-")           # six seeds, more than SEED_LINES
    assert (len(one.lines), len(one.collections)) == (1, 0)
    assert (len(few.lines), len(few.collections)) == (2, 0)            # no mean of 0.5 that neither seed has
    assert sorted(line.get_ydata()[0] for line in few.lines) == [0.0, 1.0]
    assert (len(many.lines), len(many.collections)) == (1, 1)
    assert many.lines[0].get_ydata().tolist() == [0.5, 0.5, 0.5]
    plots.plt.close(fig)


def test_the_legend_says_how_the_seeds_are_drawn():
    assert plots.seeds_note({"none": [{}]}) == ""
    assert plots.seeds_note({"none": [{}], "stop": [{}, {}]}) == " (one line per seed)"
    assert plots.seeds_note({"none": [{}] * 6}) == " (line = mean over seeds, band = min to max)"
    assert "one line per seed; more: mean" in plots.seeds_note({"none": [{}] * 6, "stop": [{}, {}]})


def test_the_loss_panel_marks_the_step_whose_model_was_kept():
    steps, loss = np.array([0.0, 100.0, 200.0]), np.array([1.0, 0.1, 0.5])
    runs = {"none": [{"train_steps": steps, "train_loss": loss, "kept_step": 100},
                     {"train_steps": steps, "train_loss": loss}]}                        # a run without KEEP: no mark
    fig, ax = plots.plt.subplots()
    plots.draw_loss(ax, runs, {}, {"none": ("black", "-")}, "loss")
    marks = [line for line in ax.lines if line.get_linestyle() == "None"]
    assert len(marks) == 1 and (marks[0].get_xdata()[0], marks[0].get_ydata()[0]) == (100, 0.1)
    plots.plt.close(fig)
