"""The training log: the gradient norm in train_log.csv, and training.png, the figure that
draws every column of the logs."""

from looped import plots
from tests.test_own_stop_loss import tiny_training


def test_every_log_has_the_gradient_norm_of_the_step_and_the_largest_one_since_the_row_before(tmp_path, monkeypatch):
    monkeypatch.setattr("looped.train.LOG_EVERY", 1)
    every_step, _ = tiny_training(tmp_path, steps=5)
    norms = [float(row["grad_norm"]) for row in every_step]
    assert list(every_step[0]) == ["step", "loss", "max_digits", "lr", "grad_norm", "grad_norm_max"]
    assert len(norms) == 5 and all(norm > 0 for norm in norms)
    assert [float(row["grad_norm_max"]) for row in every_step] == norms   # one step per row: nothing in between

    monkeypatch.setattr("looped.train.LOG_EVERY", 2)                        # the same training, a row every two steps
    rows, _ = tiny_training(tmp_path, steps=5)
    assert [int(row["step"]) for row in rows] == [0, 2, 4]
    assert [float(row["grad_norm"]) for row in rows] == [norms[0], norms[2], norms[4]]
    assert [float(row["grad_norm_max"]) for row in rows] == [norms[0], max(norms[1:3]), max(norms[3:5])]


def test_the_gradient_norm_is_the_one_before_clipping(tmp_path, monkeypatch):
    monkeypatch.setattr("looped.train.GRAD_CLIP", 1e-6)   # far below any gradient of this training
    rows, _ = tiny_training(tmp_path)
    assert all(float(row["grad_norm"]) > 1e-3 for row in rows)


def write_log(run_dir, header, rows, finished=True):
    run_dir.mkdir(parents=True)
    (run_dir / "train_log.csv").write_text("\n".join([header] + rows) + "\n")
    if finished:
        (run_dir / "metrics.json").write_text("{}")


def drawn_figure(monkeypatch, root, task="parity"):
    """Call plot_training and return (path, figure): the figure is kept open for the test."""
    figures = []
    monkeypatch.setattr(plots.plt, "close", figures.append)
    path = plots.plot_training(root, task)
    return path, figures[0]


def test_training_png_has_one_panel_for_each_column_of_the_logs(tmp_path, monkeypatch):
    root = tmp_path / "steps_300_ownstop_6"
    write_log(root / "parity" / "fixed_point" / "seed0", "step,loss,max_digits,lr,grad_norm,grad_norm_max,closed,stop_loop",
              ["0,1.0,1,1e-4,0.5,0.5,1.0,2.0", "100,0.0,2,1e-4,0.1,0.9,nan,nan"])
    # A log from before the gradient norm was written, of a run that has not finished.
    write_log(root / "parity" / "fixed_point" / "seed1", "step,loss,max_digits,lr,closed,stop_loop",
              ["0,1.2,1,1e-4,1.0,3.0", "100,0.2,2,1e-4,1.0,4.0"], finished=False)
    path, figure = drawn_figure(monkeypatch, root)
    assert path == root / "parity" / "training.png" and path.exists()
    panels = {ax.get_title(loc="left").split(":")[0]: ax for ax in figure.axes}
    assert list(panels) == ["loss", "closed", "stop_loop", "grad_norm", "grad_norm_max", "lr", "max_digits"]
    assert len(panels["loss"].lines) == 2 and len(panels["grad_norm_max"].lines) == 1   # seed 1 has no such column
    assert panels["loss"].get_yscale() == "log" and panels["stop_loop"].get_yscale() == "linear"
    assert panels["loss"].lines[0].get_ydata().min() == plots.LOSS_FLOOR                 # a loss of zero is drawn at the floor
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ["fixed_point, seed 0", "fixed_point, seed 1, unfinished"]
    assert "steps 300, ownstop 6" in figure._suptitle.get_text()


def test_the_seeds_of_a_gate_differ_in_line_style_and_a_column_that_is_not_listed_gets_a_panel_at_the_end(tmp_path, monkeypatch):
    for seed in (0, 1, 10):
        write_log(tmp_path / "parity" / "none" / f"seed{seed}", "step,loss,new_column", ["0,1.0,3.0", "100,0.5,4.0"])
    _, figure = drawn_figure(monkeypatch, tmp_path)
    assert [ax.get_title(loc="left").split(":")[0] for ax in figure.axes] == ["loss", "new_column"]
    styles = [line.get_linestyle() for line in figure.axes[0].lines]
    assert styles == ["-", "--", ":"] and len({line.get_color() for line in figure.axes[0].lines}) == 1
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ["none, seed 0", "none, seed 1", "none, seed 10"]


def test_a_task_without_a_log_gets_no_training_png(tmp_path):
    assert plots.plot_training(tmp_path, "parity") is None
    assert not (tmp_path / "parity" / "training.png").exists()


def test_make_plots_writes_training_png_next_to_compare_png(tmp_path, capsys):
    write_log(tmp_path / "parity" / "none" / "seed0", "step,loss", ["0,1.0"], finished=False)
    plots.plot_all(tmp_path)
    assert (tmp_path / "parity" / "training.png").exists()
    assert f"wrote {tmp_path / 'parity' / 'training.png'}" in capsys.readouterr().out
