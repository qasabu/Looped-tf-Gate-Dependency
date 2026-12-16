"""Evaluation after training: accuracy per input length under four stopping rules, and
per-loop curves (accuracy, relative update size, gate value).

Accuracy is always exact match: an example counts only if every mask position is right.
The evaluation never looks at the gate; it only reads the model's LoopOutput.
"""

import math

import torch

from looped.tasks import make_test_batch


@torch.no_grad()
def run_length(model, task_name: str, n_digits: int, cfg: dict, device) -> dict:
    """Evaluate cfg["n_samples"] examples of one length. Returns per-example tensors of shape
    (n_loops, n_samples): correct, confidence_loss, update, gate; plus oracle_loops = T(n)."""
    correct, confidence_loss, update, gate = [], [], [], []
    remaining = cfg["n_samples"]
    while remaining > 0:
        batch = make_test_batch(task_name, min(cfg["batch_size"], remaining), n_digits).to(device)
        remaining -= batch.x.shape[0]
        oracle_loops = int(batch.n_loops[0])
        assert (batch.n_loops == oracle_loops).all(), "all test examples of one length need the same loops"
        output = model(batch.x, n_loops=math.ceil(cfg["loop_factor"] * oracle_loops))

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
        "correct": torch.cat(correct, dim=1).cpu(),
        "confidence_loss": torch.cat(confidence_loss, dim=1).cpu(),
        "update": torch.cat(update, dim=1).cpu(),
        "gate": torch.cat(gate, dim=1).cpu(),
    }


def stopping_rule_accuracies(result: dict, converge_eps: float) -> dict:
    """Exact-match accuracy under the four stopping rules, from one run_length result."""
    correct = result["correct"].float()                          # (L, N)
    n_loops, n_samples = correct.shape
    examples = torch.arange(n_samples)
    accuracy_per_loop = correct.mean(dim=1)

    # oracle: stop at the loop the task assigns, T(n). The original test_model.
    oracle = accuracy_per_loop[result["oracle_loops"] - 1]

    # batch_confidence: one loop for everyone, the most confident on average. The original
    # test_model_adaptive.
    batch_confidence = accuracy_per_loop[result["confidence_loss"].mean(dim=1).argmin()]

    # example_confidence: each example stops at its own most confident loop.
    example_confidence = correct[result["confidence_loss"].argmin(dim=0), examples].mean()

    # converged: each example stops at the first loop whose relative update is below
    # converge_eps, or at the last loop if that never happens. (NaN at loop 0 never counts.)
    below = result["update"] < converge_eps
    first_below = below.float().argmax(dim=0)
    stop = torch.where(below.any(dim=0), first_below, torch.full_like(first_below, n_loops - 1))
    converged = correct[stop, examples].mean()

    return {
        "oracle": oracle.item(),
        "batch_confidence": batch_confidence.item(),
        "example_confidence": example_confidence.item(),
        "converged": converged.item(),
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

    accuracy = {"oracle": [], "batch_confidence": [], "example_confidence": [], "converged": []}
    oracle_loops, curves = [], {}
    for n_digits in lengths:
        result = run_length(model, task_name, n_digits, cfg, device)
        for rule, value in stopping_rule_accuracies(result, cfg["converge_eps"]).items():
            accuracy[rule].append(value)
        oracle_loops.append(result["oracle_loops"])
        if n_digits in curve_lengths:
            curves[str(n_digits)] = {
                "oracle_loops": result["oracle_loops"],
                "accuracy": result["correct"].float().mean(dim=1).tolist(),
                "update": nan_to_none(result["update"].mean(dim=1)),
                "gate": result["gate"].mean(dim=1).tolist(),
            }

    return {
        "lengths": lengths,
        "max_train_digits": max_train_digits,
        "paper_test_length": cfg["paper_test_length"],
        "oracle_loops": oracle_loops,
        "accuracy": accuracy,   # per stopping rule: one value per length
        "curves": curves,       # per curve length: one value per loop (loop k is index k - 1)
    }
