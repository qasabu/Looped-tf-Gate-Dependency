"""Tasks. Each task module exposes VOCAB_SIZE, EMBEDDING and make_batch(batch_size, min_digits, max_digits).

The generators are ported from Fan et al.'s generate_training_data.py without changing their
behavior, except two_parity, which is new. All tasks draw from NumPy's global random state, so
np.random.seed makes them reproducible.
In every task the mask covers the answer and all padding after it: the model has to predict
the padding too.
"""

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    x: torch.Tensor        # (B, T) input tokens
    y: torch.Tensor        # (B, T) target tokens
    mask: torch.Tensor     # (B, T) 1 where the loss and the accuracy count
    n_loops: torch.Tensor  # (B,)   number of loops the task assigns to each example

    def to(self, device):
        return Batch(self.x.to(device), self.y.to(device), self.mask.to(device), self.n_loops.to(device))


from looped.tasks import addition, binary_sum, copy, multiplication, parity, two_parity, unique_set  # noqa: E402

TASKS = {
    "parity": parity,
    "copy": copy,
    "addition": addition,
    "binary_sum": binary_sum,
    "multiplication": multiplication,
    "unique_set": unique_set,
    "two_parity": two_parity,
}


def make_test_batch(task_name: str, batch_size: int, n_digits: int) -> Batch:
    """A batch in which every example has exactly n_digits, as the original test functions draw it."""
    if task_name == "multiplication":
        return multiplication.make_batch(batch_size, n_digits, n_digits, test=True)
    return TASKS[task_name].make_batch(batch_size, n_digits, n_digits)
