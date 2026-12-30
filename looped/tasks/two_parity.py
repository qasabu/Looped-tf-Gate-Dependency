"""Two-speed parity: two parity problems of different length in one input.

Input  a1 ... an = b1 ... bm = pad ...     Target  5 ... 5  pa  5 ... 5  pb  pad ...
pa is the parity of a, at the first "="; pb is the parity of b alone, at the second "=".
The longer string has min_digits to max_digits bits, the shorter one 1 bit up to the length
of the longer one, and which of the two comes first is random.
Loops per example: max(n, m), so the answer to the shorter string has to be held while the
longer one is still being computed.
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 6
EMBEDDING = "onehot_linear"

EQUALS, PAD, IGNORE = 2, 3, 5  # Parity same


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    longer = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    shorter = np.random.randint(1, longer + 1)
    longer_first = np.random.randint(0, 2, size=batch_size)
    sequence_to_change = 2 * max_digits + 2
    x = np.full((batch_size, sequence_to_change), PAD)
    y = np.full((batch_size, sequence_to_change), PAD)
    mask = np.zeros((batch_size, sequence_to_change), dtype=np.int64)

    for i in range(batch_size):
        n, m = (longer[i], shorter[i]) if longer_first[i] else (shorter[i], longer[i])
        end = n + 1 + m  # position of the second "="
        x[i, :n] = np.random.randint(0, 2, size=n)
        x[i, n] = EQUALS
        x[i, n + 1:end] = np.random.randint(0, 2, size=m)
        x[i, end] = EQUALS
        y[i, :end] = IGNORE
        y[i, n] = x[i, :n].sum() % 2
        y[i, end] = x[i, n + 1:end].sum() % 2
        mask[i, n] = 1
        mask[i, end:] = 1  

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(longer))
