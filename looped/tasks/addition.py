"""Addition of two n-bit numbers, most significant bit first.

Input  a1 ... an  +  b1 ... bn  =  pad ...     Target  4 ... 4  s0 s1 ... sn  pad ...
The sum always has n + 1 digits (s0 is the carry). Loops per example: n.
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 6
EMBEDDING = "onehot_linear"

PLUS, PAD, IGNORE, EQUALS = 2, 3, 4, 5


def add_binary(a, b):
    """Add two bit arrays of equal length, most significant bit first. Returns len(a) + 1 bits."""
    total = [0] * (len(a) + 1)
    carry = 0
    for j in range(len(a)):  # j counts from the least significant bit
        s = int(a[-1 - j]) + int(b[-1 - j]) + carry
        total[-1 - j] = s % 2
        carry = s // 2
    total[0] = carry
    return total


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    n_digits = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    seq_len = 3 * (max_digits + 2)
    x = np.full((batch_size, seq_len), PAD)
    y = np.full((batch_size, seq_len), PAD)
    mask = np.zeros((batch_size, seq_len), dtype=np.int64)

    for i, n in enumerate(n_digits):
        x[i, :n] = np.random.randint(0, 2, size=n)
        x[i, n] = PLUS
        x[i, n + 1:2 * n + 1] = np.random.randint(0, 2, size=n)
        x[i, 2 * n + 1] = EQUALS
        y[i, :2 * n + 1] = IGNORE
        y[i, 2 * n + 1:3 * n + 2] = add_binary(x[i, :n], x[i, n + 1:2 * n + 1])
        mask[i, 2 * n + 1:] = 1

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(n_digits))
