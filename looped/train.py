"""Training loop: curriculum, AdamW, cosine learning-rate decay, optional EMA.

This follows the original train.py of Fan et al. step by step, with one optional addition
that is off by default: hold_loops (see loss_at_own_loop). The training code never looks at
the gate: gates are part of the model.
"""

import csv

import numpy as np
import torch
import torch.nn.functional as F
import wandb

LOG_EVERY = 100
EMA_DECAY = 0.9999
GRAD_CLIP = 1.0


def set_seed(seed: int):
    np.random.seed(seed)  # the task generators draw from NumPy's global random state
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def max_digits_at(step: int, interval: int, max_digits: int) -> int:
    """Curriculum: training starts with 1 digit and gains one digit every `interval` steps."""
    return min(1 + step // interval, max_digits)


def decay_start_step(interval: int, max_digits: int) -> int:
    """After this step the learning rate decays and EMA runs. As in the original, this is two
    intervals after the curriculum has reached max_digits."""
    return (max_digits + 1) * interval


def loss_at_own_loop(logits, batch, hold_loops: int = 0):
    """Cross-entropy on the mask positions, reading each example at its own loop n_loops[i].
    This is the loss of Fan et al. With hold_loops > 0 the example is also read at the
    hold_loops loops after its own, and the loss is the mean over these read-outs: the model
    has to keep its answer. logits: (n_loops, B, T, V)."""
    examples = torch.arange(batch.x.shape[0], device=logits.device)
    keep = batch.mask == 1
    losses = []
    for extra in range(hold_loops + 1):
        read_logits = logits[batch.n_loops - 1 + extra, examples]  # (B, T, V)
        losses.append(F.cross_entropy(read_logits[keep], batch.y[keep]))
    return torch.stack(losses).mean()


def train(model, task, cfg: dict, run_dir, device):
    """Train `model` in place on `task` (a module from looped.tasks). cfg is the config's `train`
    block. Writes train_log.csv to run_dir. With cfg["ema"], the model holds the EMA weights
    when this returns."""
    steps, interval, max_digits = cfg["steps"], cfg["curriculum_interval"], cfg["max_digits"]
    hold_loops = cfg.get("hold_loops", 0)  # 0 = the loss of Fan et al.
    decay_start = decay_start_step(interval, max_digits)

    model.train()
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps - decay_start), eta_min=0.0)
    ema = [p.detach().clone() for p in parameters] if cfg["ema"] else None

    with open(run_dir / "train_log.csv", "w", newline="") as log_file:
        log = csv.writer(log_file)
        log.writerow(["step", "loss", "max_digits", "lr"])

        for step in range(steps):
            current_max = max_digits_at(step, interval, max_digits)
            batch = task.make_batch(cfg["batch_size"], 1, current_max).to(device)
            lr = optimizer.param_groups[0]["lr"]

            # The original runs two more loops than needed; they get no gradient, so we skip them.
            output = model(batch.x, n_loops=int(batch.n_loops.max()) + hold_loops)
            loss = loss_at_own_loop(output.logits, batch, hold_loops)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP)
            optimizer.step()

            if step > decay_start:
                scheduler.step()
                if ema is not None:
                    with torch.no_grad():
                        if step == decay_start + 1:  # the original restarts the average here
                            ema = [p.detach().clone() for p in parameters]
                        else:
                            for average, p in zip(ema, parameters):
                                average.mul_(EMA_DECAY).add_(p, alpha=1 - EMA_DECAY)

            if step % LOG_EVERY == 0:
                log.writerow([step, f"{loss.item():.6e}", current_max, f"{lr:.6e}"])
                log_file.flush()
                print(f"step {step:6d}  loss {loss.item():.4f}  max_digits {current_max:2d}  lr {lr:.2e}", flush=True)
                if wandb.run is not None:
                    wandb.log({"loss": loss.item(), "lr": lr, "max_digits": current_max,
                               "grad_norm": grad_norm.item()}, step=step)

    if ema is not None:
        with torch.no_grad():
            for average, p in zip(ema, parameters):
                p.copy_(average)
