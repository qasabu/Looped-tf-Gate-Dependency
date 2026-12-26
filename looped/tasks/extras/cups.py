"""Cup game: a ball lies under the left one of three cups, and every move swaps two cups. Where is
the ball at the end?

Input  t1 ... tn  =  pad ...     Target  10 ... 10  place  pad ...
A swaps the left and the middle cup, B swaps the middle and the right cup, and x is a junk row
that does nothing. The answer is one token: left, middle or right. Half of the rows are junk.
Loops per example: n.

Not a task of Fan et al. It is the next step after parity. The order of the moves matters (A B
ends right, B A ends in the middle), so counting the moves is not enough. And the row a move
follows is a varying number of junk rows away. cups_switch.py adds moves that do not count.
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 11
EMBEDDING = "onehot_linear"

LEFT, MIDDLE, RIGHT = 0, 1, 2       # the answer: where the ball is
SWAP_LEFT, SWAP_RIGHT, JUNK = 3, 4, 5
OFF, ON = 6, 7                      # only in cups_switch.py
EQUALS, PAD, IGNORE = 8, 9, 10
NAMES = {"A": SWAP_LEFT, "B": SWAP_RIGHT, "x": JUNK, "off": OFF, "on": ON}  # how the tokens are written in texts

JUNK_SHARE = 0.5
# AFTER[move][place of the ball before the move] = its place after the move
AFTER = {SWAP_LEFT: (MIDDLE, LEFT, RIGHT), SWAP_RIGHT: (LEFT, RIGHT, MIDDLE)}


def read(text: str) -> list:
    """The tokens of an input written with the names above: read("A x B") is [3, 5, 4]."""
    return [NAMES[name] for name in text.split()]


def ball(tokens) -> int:
    """Where the ball is after these tokens. It starts under the left cup. A move after `off` does
    not count until the next `on`; the moves before the first of these two tokens count."""
    place, counts = LEFT, True
    for token in tokens:
        token = int(token)
        if token in (OFF, ON):
            counts = token == ON
        elif counts and token in AFTER:
            place = AFTER[token][place]
    return place


def draw(n: int) -> np.ndarray:
    """n tokens: each is junk with the probability JUNK_SHARE, and else one of the two moves."""
    move = np.random.randint(SWAP_LEFT, SWAP_RIGHT + 1, size=n)
    return np.where(np.random.random(n) < JUNK_SHARE, JUNK, move)


def batch_of(draw_tokens, batch_size: int, min_digits: int, max_digits: int) -> Batch:
    """A batch whose inputs come from draw_tokens(n). cups_switch.py uses it with its own tokens."""
    n_digits = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    seq_len = max_digits + 2
    x = np.full((batch_size, seq_len), PAD)
    y = np.full((batch_size, seq_len), PAD)
    mask = np.zeros((batch_size, seq_len), dtype=np.int64)

    for i, n in enumerate(n_digits):
        x[i, :n] = draw_tokens(n)
        x[i, n] = EQUALS
        y[i, :n] = IGNORE
        y[i, n] = ball(x[i, :n])
        mask[i, n:] = 1

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(n_digits))


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    return batch_of(draw, batch_size, min_digits, max_digits)
