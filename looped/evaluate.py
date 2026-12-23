"""Evaluation after training: accuracy per input length under five stopping rules, and
per-loop curves (accuracy, relative update size, gate value).

Accuracy is always exact match: an example counts only if every mask position is right.
The evaluation never looks at the gate module; it only reads the model's LoopOutput.
"""

import math

import numpy as np
import torch

from looped.tasks import make_test_batch

GATE_CLOSED = 0.5  # the gate_closed stopping rule reads an example once its gate value is below this
# gate_closed gets at least this many loops after T(n). The other rules see loop_factor * T(n) loops,
# which on short inputs is too few for a gate to close: 2 loops for an input of length 1.
GATE_CLOSED_EXTRA_LOOPS = 20
CHECK_SAMPLES = 100  # check_accuracy: inputs per length
CHECK_SEED = 1       # check_accuracy: the seed of its inputs, so that every check sees the same ones


def gate_closed_loops(oracle_loops: int, pace: float = 1.0) -> int:
    """The number of loops the gate_closed rule may look at for an input that the task gives
    oracle_loops = T(n) loops: pace * T(n) + GATE_CLOSED_EXTRA_LOOPS. The pace is 1 for a model
    that was trained with the task's loop count. A model trained without it (own_stop_loops)
    may be slower: see own_stop_pace."""
    return math.ceil(pace * oracle_loops) + GATE_CLOSED_EXTRA_LOOPS


def own_stop_pace(own_stop_loops: int, longest_train_loops: int) -> float:
    """How many times T(n) a model trained with own_stop_loops may need. In training it had
    own_stop_loops loops for every input, also for the longest one, to which the task gives
    longest_train_loops. So it may have learned to use own_stop_loops / longest_train_loops
    loops where the task counts one, and the evaluation gives it that many. Never below 1."""
    return max(1.0, own_stop_loops / longest_train_loops)


def pace_of_run(task_name: str, cfg: dict, max_train_digits: int) -> float:
    """The pace (see gate_closed_loops) for a run with the eval block cfg: 1, or own_stop_pace
    for a run that was trained without the task's loop count. For such a run, run.py sets
    cfg["own_stop_loops"] and the longest length the training reached."""
    if not cfg.get("own_stop_loops"):
        return 1.0
    longest_train_digits = cfg.get("own_stop_train_digits", max_train_digits)
    longest_train_loops = int(make_test_batch(task_name, 1, longest_train_digits).n_loops[0])
    return own_stop_pace(cfg["own_stop_loops"], longest_train_loops)


@torch.no_grad()
def run_length(model, task_name: str, n_digits: int, cfg: dict, device, pace: float = 1.0) -> dict:
    """Evaluate cfg["n_samples"] examples of one length. Returns per-example tensors of shape
    (n_loops, n_samples): correct, confidence_loss, update, gate; plus oracle_loops = T(n) and
    rule_loops, the number of loops that every rule except gate_closed may look at. pace: see
    gate_closed_loops."""
    correct, confidence_loss, update, gate = [], [], [], []
    remaining = cfg["n_samples"]
    while remaining > 0:
        batch = make_test_batch(task_name, min(cfg["batch_size"], remaining), n_digits).to(device)
        remaining -= batch.x.shape[0]
        oracle_loops = int(batch.n_loops[0])
        assert (batch.n_loops == oracle_loops).all(), "all test examples of one length need the same loops"
        rule_loops = math.ceil(cfg["loop_factor"] * oracle_loops)
        output = model(batch.x, n_loops=max(rule_loops, gate_closed_loops(oracle_loops, pace)))

        mask = batch.mask == 1                                   # (B, T)
        n_mask = mask.sum(dim=-1)                                # (B,)
        log_probs = output.logits.log_softmax(dim=-1)            # (L, B, T, V)
        prediction = log_probs.argmax(dim=-1)                    # (L, B, T)

        def mean_over_mask(values):                              # (L, B, T) -> (L, B)
            return (values * mask).sum(dim=-1) / n_mask

        correct.append(((prediction == batch.y) | ~mask).all(dim=-1))
        # Cross-entropy of the prediction against its own argmax: low means confident.
        confidence_loss.append(mean_over_mask(-log_probs.max(dim=-1).values))
        update.append(mean_over_mask(output.update))             # NaN at loop 0
        gate.append(mean_over_mask(output.gate))

    return {
        "oracle_loops": oracle_loops,
        "rule_loops": rule_loops,
        "correct": torch.cat(correct, dim=1).cpu(),
        "confidence_loss": torch.cat(confidence_loss, dim=1).cpu(),
        "update": torch.cat(update, dim=1).cpu(),
        "gate": torch.cat(gate, dim=1).cpu(),
    }


def first_loop(condition: torch.Tensor):
    """condition: (L, N) bool, one column per example. Returns (stop, found): the index of each
    example's first loop where the condition holds, or of the last loop if it never holds, and
    whether it holds in some loop."""
    found = condition.any(dim=0)
    first = condition.float().argmax(dim=0)
    return torch.where(found, first, torch.full_like(first, condition.shape[0] - 1)), found


def stopping_rule_accuracies(result: dict, converge_eps: float) -> dict:
    """Exact-match accuracy under the five stopping rules, from one run_length result."""
    correct = result["correct"].float()                          # (L, N)
    examples = torch.arange(correct.shape[1])
    seen = result["rule_loops"]  # the first four rules look at these loops only, as before gate_closed existed
    accuracy_per_loop = correct[:seen].mean(dim=1)

    # oracle: stop at the loop the task assigns, T(n). The original test_model.
    oracle = accuracy_per_loop[result["oracle_loops"] - 1]

    # batch_confidence: one loop for everyone, the most confident on average. The original
    # test_model_adaptive.
    batch_confidence = accuracy_per_loop[result["confidence_loss"][:seen].mean(dim=1).argmin()]

    # example_confidence: each example stops at its own most confident loop.
    example_confidence = correct[result["confidence_loss"][:seen].argmin(dim=0), examples].mean()

    # converged: each example stops at the first loop whose relative update is below
    # converge_eps, or at the last loop if that never happens. (NaN at loop 0 never counts.)
    stop, _ = first_loop(result["update"][:seen] < converge_eps)
    converged = correct[stop, examples].mean()

    # gate_closed: each example stops at the first loop in which its gate is closed (its mean
    # over the answer positions is below GATE_CLOSED). This is the model's own stop. An example
    # whose gate never closes counts as wrong: the model did not say that it had finished.
    stop, closed = first_loop(result["gate"] < GATE_CLOSED)
    gate_closed = (correct[stop, examples] * closed).mean()

    return {
        "oracle": oracle.item(),
        "batch_confidence": batch_confidence.item(),
        "example_confidence": example_confidence.item(),
        "converged": converged.item(),
        "gate_closed": gate_closed.item(),
    }


def nan_to_none(values: torch.Tensor) -> list:
    """A list for JSON, with NaN written as null."""
    return [None if math.isnan(v) else v for v in values.tolist()]


def evaluate(model, task_name: str, cfg: dict, max_train_digits: int, device) -> dict:
    """Evaluate every length in cfg["lengths"] = [first, last]. cfg is the config's `eval` block.
    Returns the content of metrics.json."""
    model.eval()
    first, last = cfg["lengths"]
    lengths = list(range(first, last + 1))
    # Per-loop curves are stored only for a few lengths, to keep the file small.
    curve_lengths = cfg.get("curve_lengths") or [max_train_digits, cfg["paper_test_length"]]

    accuracy = {"oracle": [], "batch_confidence": [], "example_confidence": [], "converged": [], "gate_closed": []}
    # Where gate_closed stops: the share of examples whose gate closed (right or wrong), and their mean loop (1 = first loop).
    gate_closed = {"share": [], "mean_loop": []}
    oracle_loops, curves = [], {}
    pace = pace_of_run(task_name, cfg, max_train_digits)
    for n_digits in lengths:
        result = run_length(model, task_name, n_digits, cfg, device, pace)
        for rule, value in stopping_rule_accuracies(result, cfg["converge_eps"]).items():
            accuracy[rule].append(value)
        oracle_loops.append(result["oracle_loops"])
        stop, found = first_loop(result["gate"] < GATE_CLOSED)
        gate_closed["share"].append(found.float().mean().item())
        gate_closed["mean_loop"].append((stop[found] + 1).float().mean().item() if found.any() else None)
        if n_digits in curve_lengths:
            curves[str(n_digits)] = {
                "oracle_loops": result["oracle_loops"],
                "accuracy": result["correct"][:result["rule_loops"]].float().mean(dim=1).tolist(),
                "update": nan_to_none(result["update"][:result["rule_loops"]].mean(dim=1)),
                "gate": result["gate"][:result["rule_loops"]].mean(dim=1).tolist(),
            }

    return {
        "lengths": lengths,
        "max_train_digits": max_train_digits,
        "paper_test_length": cfg["paper_test_length"],
        "oracle_loops": oracle_loops,
        "accuracy": accuracy,   # per stopping rule: one value per length
        "gate_closed": gate_closed,  # one value per length; mean_loop is null where no gate closed
        "curves": curves,       # per curve length: one value per loop (loop k is index k - 1)
    }


def check_accuracy(model, task_name: str, cfg: dict, train_digits: int, rule: str, device) -> float:
    """Exact-match accuracy under one stopping rule at the training lengths: the mean over the
    lengths 1 to train_digits, with CHECK_SAMPLES inputs each. This is the check of a run with
    KEEP (see train.py): it says whether the model solves what it is trained on, and it uses no
    input longer than the training has. cfg is the config's `eval` block.
    The inputs are the same in every call. NumPy's random state and the model's mode are put
    back afterwards, so a training draws the same batches with and without checks."""
    was_training, random_state = model.training, np.random.get_state()
    np.random.seed(CHECK_SEED)
    model.eval()
    pace = pace_of_run(task_name, cfg, train_digits)
    cfg = {**cfg, "n_samples": CHECK_SAMPLES}
    accuracies = [stopping_rule_accuracies(run_length(model, task_name, n_digits, cfg, device, pace),
                                           cfg["converge_eps"])[rule] for n_digits in range(1, train_digits + 1)]
    model.train(was_training)
    np.random.set_state(random_state)
    return sum(accuracies) / len(accuracies)
