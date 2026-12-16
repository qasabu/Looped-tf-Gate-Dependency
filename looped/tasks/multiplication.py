"""Multiplication of an n1-bit number by an n2-bit number.

Input  a1 ... a_n1  *  b1 ... b_n2  =  pad ...     Target  4 ... 4  product  pad ...
The operands are written most significant bit first; the product has n1 + n2 digits and is
written least significant bit first (as in the original).

"Length" means n2, the second operand: min_digits and max_digits apply to it. The first
operand has 1 or 2 digits in training and exactly 2 at test. Loops per example: n1 * n2.
"""

import numpy as np
import torch

from looped.tasks import Batch

VOCAB_SIZE = 6
EMBEDDING = "onehot_linear"

TIMES, PAD, IGNORE, EQUALS = 2, 3, 4, 5


def multiply_binary(a, b):
    """Multiply two bit arrays (most significant bit first).
    Returns len(a) + len(b) bits, least significant bit first."""
    a = [int(bit) for bit in a[::-1]]
    b = [int(bit) for bit in b[::-1]]
    product = [0] * (len(a) + len(b))
    for i in range(len(b)):
        carry = 0
        for j in range(len(a)):
            s = b[i] * a[j] + product[i + j] + carry
            product[i + j] = s % 2
            carry = s // 2
        product[i + len(a)] = carry
    return product


def make_batch(batch_size: int, min_digits: int, max_digits: int, test: bool = False) -> Batch:
    n1_digits = np.random.randint(1, 3, size=batch_size)
    if test:
        # The original draws the first length again at test; keeping both draws keeps the
        # random stream identical.
        n1_digits = np.random.randint(2, 3, size=batch_size)
    n2_digits = np.random.randint(min_digits, max_digits + 1, size=batch_size)
    seq_len = 4 * (max_digits + 2)
    x = np.full((batch_size, seq_len), PAD)
    y = np.full((batch_size, seq_len), PAD)
    mask = np.zeros((batch_size, seq_len), dtype=np.int64)

    for i, (n1, n2) in enumerate(zip(n1_digits, n2_digits)):
        answer_start = n1 + n2 + 1
        x[i, :n1] = np.random.randint(0, 2, size=n1)
        x[i, n1] = TIMES
        x[i, n1 + 1:answer_start] = np.random.randint(0, 2, size=n2)
        x[i, answer_start] = EQUALS
        y[i, :answer_start] = IGNORE
        y[i, answer_start:answer_start + n1 + n2] = multiply_binary(x[i, :n1], x[i, n1 + 1:answer_start])
        mask[i, answer_start:] = 1

    return Batch(torch.tensor(x), torch.tensor(y), torch.tensor(mask), torch.tensor(n1_digits * n2_digits))
