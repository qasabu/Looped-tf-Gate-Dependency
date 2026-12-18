"""compare_all.png has the runs of all loss settings with the same number of training steps."""

import json

import yaml

from looped import plots


def fake_run(run_dir):
    """The files that the figures read from a finished run. The values do not matter here."""
    run_dir.mkdir(parents=True)
    (run_dir / "train_log.csv").write_text("step,loss\n0,1.0\n")
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"eval": {"converge_eps": 1e-3}}))
    (run_dir / "metrics.json").write_text(json.dumps({}))


def test_compare_all_groups_folders_by_training_steps(tmp_path, monkeypatch):
    for run in ["parity/none/seed0",                    # the configs' training: the only folder with these steps
                "steps_50/parity/none/seed0",
                "steps_50_hold_2/parity/none/seed0",
                "steps_50_stop_2/parity/stop/seed0",
                "steps_50_hold_2_window_2/parity/none/seed0",
                "steps_70_stop_2/parity/stop/seed0"]:   # other steps: never in the figure of steps_50
        fake_run(tmp_path / run)
    drawn = {}
    monkeypatch.setattr(plots, "draw_compare", lambda path, task, note, runs, unfinished, styles, mixed_losses:
                        drawn.update(path=path, note=note, runs=runs, styles=styles) or path)

    # Asked from any folder of the group, the figure is in the folder without a loss setting.
    path = plots.plot_task_all(tmp_path / "steps_50_stop_2", "parity")
    assert path == tmp_path / "steps_50" / "parity" / "compare_all.png"
    assert drawn["note"] == " (training: steps 50)"
    assert list(drawn["runs"]) == ["none, paper's loss", "none, hold 2", "stop, stop 2", "none, window 2, hold 2"]
    # The color is the model (a gate, or a gate with an attention window), the line style is the loss setting.
    blue, green, violet = plots.GATE_COLORS["none"], plots.EXTRA_COLORS[0], plots.EXTRA_COLORS[1]
    assert drawn["styles"] == {"none, paper's loss": (blue, "-"), "none, hold 2": (blue, "--"),
                               "stop, stop 2": (green, "-."), "none, window 2, hold 2": (violet, "--")}

    # With one folder only, compare.png already shows everything.
    assert plots.plot_task_all(tmp_path, "parity") is None
    assert plots.plot_task_all(tmp_path / "steps_70_stop_2", "parity") is None
