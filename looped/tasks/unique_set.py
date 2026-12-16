"""Unique set: list the distinct symbols of a sequence in the order of their first appearance.

Input  s1 ... sn  =  pad ...     Target  52 ... 52  distinct symbols  pad ...
Symbols are 0-49. Loops per example: n. (The original calls this task "dict".)
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 60  # as in the original, although only tokens 0-53 occur
EMBEDDING = "table"

N_SYMBOLS = 50
EQUALS, IGNORE, PAD = 51, 52, 53


def make_batch(batch_size: int, min_digits: int, max_digits: int) -> Batch:
    n_digits = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    seq_len = 2 * (max_digits + 2)
    x = np.full((batch_size, seq_len), PAD)
    y = np.full((batch_size, seq_len), PAD)
    mask = np.zeros((batch_size, seq_len), dtype=np.int64)

    for i, n in enumerate(n_digits):
        x[i, :n] = np.random.randint(0, N_SYMBOLS, size=n)
        x[i, n] = EQUALS
        y[i, :n] = IGNORE
        distinct = list(dict.fromkeys(x[i, :n].tolist()))  # keeps the order of first appearance
        y[i, n:n + len(distinct)] = distinct
        mask[i, n:] = 1

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(n_digits))
