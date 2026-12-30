"""Training loop: curriculum, AdamW, cosine learning-rate decay, optional EMA.

This follows the original train.py of Fan et al. step by step, with three optional additions
that are off by default: hold_loops (see loss_at_own_loop), stop_loops (see stop_loss) and
progress_loops (see progress_step).
The training code never looks inside a gate: gates are part of the model. The stop loss
only reads the gate values the model returns.
"""

import csv

import numpy as np
import torch
import torch.nn.functional as F
import wandb

LOG_EVERY = 100
EMA_DECAY = 0.9999
GRAD_CLIP = 1.0
STOP_WEIGHT = 1.0  # the loss with stop_loops is: loss at the own loop + STOP_WEIGHT * stop loss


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


def progress_step(model, batch, progress_loops: int):
    """The progress loss, after the "incremental progress training" of Bansal et al., "End-to-end
    Algorithm Synthesis with Recurrent Networks" (NeurIPS 2022), for a looped transformer.

    The model first runs a random number s of loops without gradient, from s = 0 up to the
    largest loop count of the batch. Its state after these loops is a plain starting point: no
    gradient reaches the loops that made it. Training continues from this state, and each
    example is read once, at the loop
        r_i = max(n_loops[i], s + 1) + u_i,   u_i drawn from 0 .. progress_loops,
    never before its own loop, and at least one loop after the start. An example whose own loop
    lies inside the s loops without gradient is read later than its own loop: it has to keep
    its answer. So the model cannot learn to time its answer by the loop number, because the
    gradient never sees the loops before s and the reading loop varies; it is asked instead to
    reach the answer from wherever the loops have got to, and to stay there. Returns the loss
    and the output of the loops with gradient."""
    n_loops = batch.n_loops
    s = int(torch.randint(0, int(n_loops.max()) + 1, ()).item())
    h0 = None
    if s > 0:
        with torch.no_grad():
            h0 = model(batch.x, n_loops=s).state.detach()
    extra = torch.randint(0, progress_loops + 1, n_loops.shape, device=n_loops.device)
    read = torch.clamp(n_loops, min=s + 1) + extra                      # loop counted from 1
    output = model(batch.x, n_loops=int(read.max()) - s, h0=h0, first_loop=s)
    examples = torch.arange(batch.x.shape[0], device=n_loops.device)
    read_logits = output.logits[read - s - 1, examples]                  # (B, T, V)
    keep = batch.mask == 1
    return F.cross_entropy(read_logits[keep], batch.y[keep]), output


def stop_loss(gate, batch):
    """Binary cross-entropy between the gate and its target on the mask positions. The target
    is open (1) in the loops up to the example's own loop n_loops[i] and closed (0) in every
    later loop: the rows that hold the answer take the block's proposals until the answer is
    there, and are frozen after it. gate: (n_loops, B, T), the mean gate value of each row."""
    loops = torch.arange(1, gate.shape[0] + 1, device=gate.device)
    target = (loops[:, None] <= batch.n_loops[None, :]).float()   # (n_loops, B)
    target = target[:, :, None].expand_as(gate)
    keep = (batch.mask == 1).expand_as(gate)
    return F.binary_cross_entropy(gate[keep], target[keep])


def train(model, task, cfg: dict, run_dir, device):
    """Train `model` in place on `task` (a module from looped.tasks). cfg is the config's `train`
    block. Writes train_log.csv to run_dir. With cfg["ema"], the model holds the EMA weights
    when this returns."""
    steps, interval, max_digits = cfg["steps"], cfg["curriculum_interval"], cfg["max_digits"]
    hold_loops = cfg.get("hold_loops", 0)  # 0 = the loss of Fan et al.
    stop_loops = cfg.get("stop_loops", 0)  # 0 = no stop loss
    progress_loops = cfg.get("progress_loops", 0)  # 0 = no progress loss
    if progress_loops and (hold_loops or stop_loops):
        raise ValueError("progress_loops replaces the loss at the own loop and cannot be combined with "
                         "hold_loops or stop_loops")
    extra_loops = max(hold_loops, stop_loops)
    decay_start = decay_start_step(interval, max_digits)

    model.train()
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps - decay_start), eta_min=0.0)
    ema = [p.detach().clone() for p in parameters] if cfg["ema"] else None

    with open(run_dir / "train_log.csv", "w", newline="") as log_file:
        log = csv.writer(log_file)
        # With the stop loss, "loss" is the sum and two more columns hold its parts.
        log.writerow(["step", "loss", "max_digits", "lr"] + (["answer_loss", "stop_loss"] if stop_loops else []))

        for step in range(steps):
            current_max = max_digits_at(step, interval, max_digits)
            batch = task.make_batch(cfg["batch_size"], 1, current_max).to(device)
            lr = optimizer.param_groups[0]["lr"]

            if progress_loops:
                loss, output = progress_step(model, batch, progress_loops)
            else:
                # The original runs two more loops than needed; they get no gradient, so we skip them.
                output = model(batch.x, n_loops=int(batch.n_loops.max()) + extra_loops)
                loss = loss_at_own_loop(output.logits, batch, hold_loops)
            if stop_loops:
                if not output.gate.requires_grad:
                    raise ValueError("The stop loss trains a gate to close, and this model has no gate to train.")
                answer_loss, gate_loss = loss, stop_loss(output.gate, batch)
                loss = answer_loss + STOP_WEIGHT * gate_loss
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
                parts = {"answer_loss": answer_loss.item(), "stop_loss": gate_loss.item()} if stop_loops else {}
                log.writerow([step, f"{loss.item():.6e}", current_max, f"{lr:.6e}"] + [f"{v:.6e}" for v in parts.values()])
                log_file.flush()
                print(f"step {step:6d}  loss {loss.item():.4f}  max_digits {current_max:2d}  lr {lr:.2e}"
                      + "".join(f"  {name} {value:.4f}" for name, value in parts.items()), flush=True)
                if wandb.run is not None:
                    wandb.log({"loss": loss.item(), "lr": lr, "max_digits": current_max,
                               "grad_norm": grad_norm.item(), **parts}, step=step)

    if ema is not None:
        with torch.no_grad():
            for average, p in zip(ema, parameters):
                p.copy_(average)
