"""Binary sum: count the ones in a bit string and write the count in binary, least significant bit first.

Input  b1 ... bn  =  pad ...     Target  4 ... 4  count (LSB first)  pad ...
A count of 0 has no digits, so its answer is only padding (as in the original).
Loops per example: n. (The original calls this task "sum_reverse".)
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 6
EMBEDDING = "onehot_linear"

PAD, IGNORE, EQUALS = 3, 4, 5
EXTRA_POSITIONS = 7  # the original pads this task with 7 extra positions


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    n_digits = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    seq_len = max_digits + 2 + EXTRA_POSITIONS
    x = np.full((batch_size, seq_len), PAD)
    y = np.full((batch_size, seq_len), PAD)
    mask = np.zeros((batch_size, seq_len), dtype=np.int64)

    for i, n in enumerate(n_digits):
        x[i, :n] = np.random.randint(0, 2, size=n)
        x[i, n] = EQUALS
        y[i, :n] = IGNORE
        count = int(x[i, :n].sum())
        count_bits = [(count >> j) & 1 for j in range(count.bit_length())]  # LSB first
        y[i, n:n + len(count_bits)] = count_bits
        mask[i, n:] = 1

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(n_digits))
