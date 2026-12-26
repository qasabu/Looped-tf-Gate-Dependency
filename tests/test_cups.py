"""The cup game of looped/tasks/extras/: the rules, the two levels, and that a run works."""

import numpy as np
import pytest
import yaml

from looped import plots
from looped.cli import parse_names
from looped.run import CONFIG_DIR, run
from looped.tasks import PAPER_TASKS, TASKS, make_test_batch
from looped.tasks.extras import EXTRA_TASKS, cups, cups_switch
from looped.tasks.extras.cups import (EQUALS, IGNORE, JUNK, LEFT, MIDDLE, OFF, ON, PAD, RIGHT, SWAP_LEFT, SWAP_RIGHT,
                                      ball, read)

LEVELS = {"cups": cups, "cups_switch": cups_switch}


def by_hand(tokens):
    """The same game played with a row of three cups."""
    row, counts = ["ball", "empty", "empty"], True
    for token in tokens:
        if token == OFF:
            counts = False
        elif token == ON:
            counts = True
        elif token == SWAP_LEFT and counts:
            row[0], row[1] = row[1], row[0]
        elif token == SWAP_RIGHT and counts:
            row[1], row[2] = row[2], row[1]
    return row.index("ball")


def inputs(level, n_inputs, n, seed=0):
    np.random.seed(seed)
    return [level.draw(n) for _ in range(n_inputs)]


def test_the_examples_of_the_texts():
    assert ball(read("")) == LEFT, "the ball starts under the left cup"
    assert ball(read("A")) == MIDDLE and ball(read("B")) == LEFT
    assert ball(read("A x B x x A")) == RIGHT
    assert ball(read("A B")) == RIGHT and ball(read("B A")) == MIDDLE, "the order of the moves matters"
    assert ball(read("A off B A on B")) == RIGHT
    assert ball(read("A B A B")) == MIDDLE, "the same moves, all counted"


def test_the_ball_follows_the_cups():
    np.random.seed(0)
    any_tokens = [np.random.randint(SWAP_LEFT, ON + 1, size=n) for n in np.random.randint(0, 40, size=500)]
    for tokens in any_tokens + inputs(cups, 300, 30) + inputs(cups_switch, 300, 30):
        assert ball(tokens) == by_hand(tokens), tokens
    assert {ball(tokens) for tokens in any_tokens} == {LEFT, MIDDLE, RIGHT}


def test_junk_rows_change_nothing():
    for tokens in inputs(cups, 300, 30) + inputs(cups_switch, 300, 30):
        assert ball(tokens) == ball(tokens[tokens != JUNK])
    assert ball(read("x x A x x x x B x")) == ball(read("A B"))


def test_the_nearest_switch_before_a_move_decides():
    assert ball(read("off A")) == LEFT and ball(read("on A")) == MIDDLE
    assert ball(read("off on A")) == MIDDLE and ball(read("on off A")) == LEFT
    assert ball(read("off off A")) == LEFT and ball(read("off x B x A")) == LEFT, "it stays off until the next on"
    assert ball(read("A off")) == MIDDLE, "a move before the switch is not changed by it"
    for tokens in inputs(cups_switch, 500, 30):
        counts, kept = True, []
        for token in tokens:  # drop every move that comes after an off
            counts = {OFF: False, ON: True}.get(int(token), counts)
            if counts or token not in (SWAP_LEFT, SWAP_RIGHT):
                kept.append(token)
        assert ball(tokens) == ball(kept)


@pytest.mark.parametrize("name", LEVELS)
def test_a_batch_has_the_layout_of_parity(name):
    np.random.seed(0)
    batch = LEVELS[name].make_batch(400, 1, 20)
    assert batch.x.shape == batch.y.shape == batch.mask.shape == (400, 22)
    assert set(batch.n_loops.tolist()) == set(range(1, 21)), "every length from 1 to 20, both ends included"
    for x, y, mask, n in zip(batch.x.tolist(), batch.y.tolist(), batch.mask.tolist(), batch.n_loops.tolist()):
        assert x[n] == EQUALS and set(x[n + 1:]) == {PAD} and EQUALS not in x[:n] and PAD not in x[:n]
        assert y[:n] == [IGNORE] * n and y[n] == by_hand(x[:n]) and set(y[n + 1:]) == {PAD}
        assert mask == [0] * n + [1] * (22 - n), "the loss counts the answer and the padding after it"
    assert batch.x.max() < LEVELS[name].VOCAB_SIZE and batch.y.max() < LEVELS[name].VOCAB_SIZE
    seen = {token for x, n in zip(batch.x.tolist(), batch.n_loops.tolist()) for token in x[:n]}
    assert seen == {SWAP_LEFT, SWAP_RIGHT, JUNK} | ({OFF, ON} if name == "cups_switch" else set()), "the tokens of its own level"


def test_the_tokens_of_the_two_levels():
    def shares(level):
        tokens = np.concatenate(inputs(level, 2000, 20))
        return {token: (tokens == token).mean() for token in (SWAP_LEFT, SWAP_RIGHT, JUNK, OFF, ON)}, set(tokens.tolist())

    share, seen = shares(cups)
    assert seen == {SWAP_LEFT, SWAP_RIGHT, JUNK}, "no switch in cups"
    assert abs(share[JUNK] - 0.5) < 0.02 and abs(share[SWAP_LEFT] - 0.25) < 0.02 and abs(share[SWAP_RIGHT] - 0.25) < 0.02

    share, seen = shares(cups_switch)
    assert seen == {SWAP_LEFT, SWAP_RIGHT, JUNK, OFF, ON}
    assert abs(share[OFF] - 0.1) < 0.02 and abs(share[ON] - 0.1) < 0.02, "a fifth of the rows, off and on alike"
    assert abs(share[JUNK] - 0.2) < 0.02 and abs(share[SWAP_LEFT] - 0.3) < 0.02 and abs(share[SWAP_RIGHT] - 0.3) < 0.02


@pytest.mark.parametrize("name", LEVELS)
def test_no_answer_is_rare(name):
    answers = np.array([ball(tokens) for tokens in inputs(LEVELS[name], 3000, 20)])
    for place in (LEFT, MIDDLE, RIGHT):
        assert 0.25 < (answers == place).mean() < 0.42, "a model that always says one place is right in about a third"


def test_the_switch_changes_many_answers():
    """If it did not, a model could ignore the switch and still look good."""
    tokens = inputs(cups_switch, 3000, 20)
    ignored = np.array([ball(t) != ball(t[(t != OFF) & (t != ON)]) for t in tokens])
    assert ignored.mean() > 0.3, "the answer differs if every move is counted"
    always_off = np.array([ball(t) != ball(t[:np.flatnonzero(t == OFF)[0]] if (t == OFF).any() else t) for t in tokens])
    assert always_off.mean() > 0.2, "and if nothing counts after the first off"


@pytest.mark.parametrize("name", LEVELS)
def test_a_seed_gives_the_same_batch_again(name):
    np.random.seed(3)
    first = LEVELS[name].make_batch(16, 1, 12)
    np.random.seed(3)
    again = LEVELS[name].make_batch(16, 1, 12)
    assert (first.x == again.x).all() and (first.y == again.y).all() and (first.n_loops == again.n_loops).all()
    assert not (first.x == LEVELS[name].make_batch(16, 1, 12).x).all()


def test_a_test_batch_has_one_length():
    batch = make_test_batch("cups_switch", 8, 7)
    assert batch.n_loops.tolist() == [7] * 8 and batch.x.shape == (8, 9)


def test_all_means_the_six_tasks_of_the_paper():
    assert EXTRA_TASKS == LEVELS and not set(EXTRA_TASKS) & set(PAPER_TASKS)
    assert list(TASKS) == list(PAPER_TASKS) + list(EXTRA_TASKS) and len(PAPER_TASKS) == 6
    assert parse_names("all", list(TASKS), "task", list(PAPER_TASKS)) == list(PAPER_TASKS)
    assert parse_names("cups,cups_switch", list(TASKS), "task", list(PAPER_TASKS)) == ["cups", "cups_switch"]
    assert parse_names("all", ["none", "stop"], "gate") == ["none", "stop"], "for gates, all is still every gate"


def test_every_task_has_its_config():
    parity = yaml.safe_load((CONFIG_DIR / "parity.yaml").read_text())
    for name in TASKS:
        assert yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())["task"] == name
    for name in EXTRA_TASKS:
        assert {**yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text()), "task": "parity"} == parity


@pytest.mark.parametrize("name", LEVELS)
def test_a_whole_run(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metrics = run(name, "fixed_point", 0, smoke=True, ownstop=6, loopcost=0.02, attention="nearest")
    run_dir = tmp_path / "results_smoke" / name / "fixed_point" / "seed0"
    assert metrics["task"] == name and set(metrics["accuracy"]) == set(plots.STOPPING_RULES)
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["task"] == name
    assert (run_dir / "model.pt").exists() and (run_dir.parent.parent / "compare.png").exists()
