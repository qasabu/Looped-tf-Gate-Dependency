"""Parity: is the number of ones in a bit string odd?

Input  b1 ... bn =  pad ...     Target  5 ... 5  parity  pad ...
Loops per example: n.
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 6
EMBEDDING = "onehot_linear"

EQUALS, PAD, IGNORE = 2, 3, 5


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    n_digits = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    seq_len = max_digits + 2
    x = np.full((batch_size, seq_len), PAD)
    y = np.full((batch_size, seq_len), PAD)
    mask = np.zeros((batch_size, seq_len), dtype=np.int64)

    for i, n in enumerate(n_digits):
        x[i, :n] = np.random.randint(0, 2, size=n)
        x[i, n] = EQUALS
        y[i, :n] = IGNORE
        y[i, n] = x[i, :n].sum() % 2
        mask[i, n:] = 1

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(n_digits))
