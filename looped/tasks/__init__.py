"""Tasks. Each task module exposes VOCAB_SIZE, EMBEDDING and make_batch(batch_size, min_digits, max_digits).

The generators of the paper's six tasks are ported from Fan et al.'s generate_training_data.py
without changing their behavior. The tasks in extras/ are ours. All of them draw from NumPy's
global random state, so np.random.seed makes them reproducible.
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


from looped.tasks import addition, binary_sum, copy, multiplication, parity, unique_set  # noqa: E402
from looped.tasks.extras import EXTRA_TASKS  # noqa: E402

PAPER_TASKS = {
    "parity": parity,
    "copy": copy,
    "addition": addition,
    "binary_sum": binary_sum,
    "multiplication": multiplication,
    "unique_set": unique_set,
}
# Every task a command can name: the paper's six and the extra tasks of looped/tasks/extras/.
# "all" on the command line means PAPER_TASKS (see parse_names in cli.py).
TASKS = {**PAPER_TASKS, **EXTRA_TASKS}


def make_test_batch(task_name: str, batch_size: int, n_digits: int) -> Batch:
    """A batch in which every example has exactly n_digits, as the original test functions draw it."""
    if task_name == "multiplication":
        return multiplication.make_batch(batch_size, n_digits, n_digits, test=True)
    return TASKS[task_name].make_batch(batch_size, n_digits, n_digits)
