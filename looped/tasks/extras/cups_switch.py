"""Cup game with a switch: the cup game of cups.py, and moves that do not count.

Input  t1 ... tn  =  pad ...     Target  10 ... 10  place  pad ...
The tokens of cups.py and two more: after `off` the moves do not count, after `on` they count
again. Before the first of them the moves count. A fifth of the rows are `off` or `on`, a fifth
are junk and the rest are moves. Loops per example: n.

A move that does not count is the same token as one that counts, so a row cannot tell from its
own token whether it counts: it has to find the nearest `off` or `on` before it. In
"A off B A on B" the ball ends right; if all four moves counted, it would end in the middle.
"""

import numpy as np

from looped.tasks import Batch
from looped.tasks.extras import cups
from looped.tasks.extras.cups import EMBEDDING, VOCAB_SIZE  # noqa: F401  (every task module has these two)
from looped.tasks.extras.cups import JUNK, OFF, ON, SWAP_LEFT, SWAP_RIGHT

SWITCH_SHARE, JUNK_SHARE = 0.2, 0.2  # less junk than in cups.py, because the moves that do not count come on top


def draw(n: int) -> np.ndarray:
    """n tokens: `off` or `on` with the probability SWITCH_SHARE, junk with JUNK_SHARE, else one of
    the two moves. `off` and `on` are drawn alike, whatever the switch is at, so `off off` and an
    `on` at the start occur."""
    kind = np.random.random(n)
    switch = np.random.randint(OFF, ON + 1, size=n)
    move = np.random.randint(SWAP_LEFT, SWAP_RIGHT + 1, size=n)
    return np.where(kind < SWITCH_SHARE, switch, np.where(kind < SWITCH_SHARE + JUNK_SHARE, JUNK, move))


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    return cups.batch_of(draw, batch_size, min_digits, max_digits)
