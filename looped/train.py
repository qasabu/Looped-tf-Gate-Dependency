"""Training loop: curriculum, AdamW, cosine learning-rate decay, optional EMA.

This follows the original train.py of Fan et al. step by step, with optional additions that
are off by default: hold_loops (see loss_at_own_loop), stop_loops (see stop_loss),
own_stop_loops (see loss_at_own_stop), which trains without the task's loop count,
loop_cost (see loops_used), which makes every loop before the model's own stop cost a little,
wrong_stop_cost (see wrong_stop), which makes a closed gate cost while the answer is wrong,
and keep_every (see train), which saves and checks the model during the training and ends
with the best checked model.
The training code never looks inside a gate: gates are part of the model. The stop loss, the
loss at the own stop, the loop cost and the cost of a wrong stop only read the gate values the
model returns.
"""

import csv

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from looped.evaluate import GATE_CLOSED, first_loop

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


def loss_at_own_stop(logits, gate, batch):
    """Cross-entropy on the mask positions, reading each example at the loop where the model
    itself says "finished": the first loop in which its gate is closed (the mean gate value of
    its mask positions is below GATE_CLOSED, the same rule as the gate_closed stopping rule of
    the evaluation). An example whose gate never closes is read at the last loop. The task's
    loop count batch.n_loops is not used. Training a looped model until its own fixed-point
    stop, without a step count, follows Movahedi et al., "Fixed-Point Reasoners" (arXiv
    2606.18206). logits: (n_loops, B, T, V), gate: (n_loops, B, T).
    Returns the loss, the share of examples whose gate closed, and the mean loop at which
    these closed (1 = first loop; NaN if none closed)."""
    examples = torch.arange(batch.x.shape[0], device=logits.device)
    keep = batch.mask == 1
    with torch.no_grad():  # where to read is the model's choice; the loss trains what is read there
        gate_of_example = (gate * keep).sum(dim=-1) / keep.sum(dim=-1)  # (n_loops, B)
        stop, closed = first_loop(gate_of_example < GATE_CLOSED)
        mean_loop = (stop[closed] + 1).float().mean()  # NaN if no gate closed
    read_logits = logits[stop, examples]  # (B, T, V)
    return F.cross_entropy(read_logits[keep], batch.y[keep]), closed.float().mean(), mean_loop


def loops_used(gate, batch):
    """How many loops each example runs before its gate closes, in a form that has a gradient.
    The loop where loss_at_own_stop reads is a whole number that the model picked, so a cost on
    it would train nothing. Here, with z_k the gate value of the example in loop k (the mean
    over its mask positions; 1 = open, 0 = closed), the example is still running in loop k with
    the weight z_1 * z_2 * ... * z_k, and the loops used are the sum of these weights over all
    loops. For a gate that is fully open and then fully closed this is the number of open
    loops. A cost on it pushes the gate to close earlier. The idea of a cost per step of
    computation comes from the ponder cost of Adaptive Computation Time (Graves, arXiv
    1603.08983). The task's loop count batch.n_loops is not used.
    gate: (n_loops, B, T). Returns (B,)."""
    keep = batch.mask == 1
    gate_of_example = (gate * keep).sum(dim=-1) / keep.sum(dim=-1)  # (n_loops, B)
    return gate_of_example.cumprod(dim=0).sum(dim=0)


def wrong_stop(logits, gate, batch):
    """How much the model stands still while its answer is wrong, in a form that has a gradient
    for the gate only. loss_at_own_stop takes the loop where the gate closes as given: when a
    model stops too early, that loss asks for the right answer at a loop where the answer cannot
    be yet, and nothing asks the model to go on. This term does. For every loop and every mask
    position it multiplies two numbers:
        closed = 1 - z   z is the gate value of the example in this loop (the mean over its
                         mask positions; 1 = open, 0 = closed)
        wrong            the cross-entropy at this position, read in this loop
    and returns the mean over all loops and mask positions. No gradient goes through `wrong`:
    the answer is trained by the answer loss alone, and the term can only ask the gate to stay
    open. It is zero while the gate is open, whatever the answer, and zero once the gate is
    closed on a right answer. If every gate is closed in every loop, it is the mean over the
    loops of the answer loss read there. A cost on it holds against the loop cost: that one
    asks to stop sooner, this one not before the answer is right. It uses the labels, as every
    loss does, and not the task's loop count batch.n_loops.
    logits: (n_loops, B, T, V), gate: (n_loops, B, T). Returns one number."""
    keep = batch.mask == 1
    closed = 1 - (gate * keep).sum(dim=-1) / keep.sum(dim=-1)  # (n_loops, B)
    with torch.no_grad():
        wrong = F.cross_entropy(logits[:, keep].flatten(0, 1), batch.y[keep].repeat(len(logits)), reduction="none")
    closed_at_position = closed[:, :, None].expand_as(gate)[:, keep]  # (n_loops, mask positions of the batch)
    return (closed_at_position.flatten() * wrong).mean()


def exchange(parameters, others):
    """Swap the values of two lists of tensors, in place."""
    with torch.no_grad():
        for p, other in zip(parameters, others):
            held = p.detach().clone()
            p.copy_(other)
            other.copy_(held)


def train(model, task, cfg: dict, run_dir, device, check=None):
    """Train `model` in place on `task` (a module from looped.tasks). cfg is the config's `train`
    block. Writes train_log.csv to run_dir, one row every LOG_EVERY steps. With cfg["ema"], the
    model holds the EMA weights when this returns.

    Every row of the log has the gradient norm of its step (before clipping) and, as
    grad_norm_max, the largest gradient norm of the steps since the row before: a single step
    with a large gradient is then in the log although its own row is not.

    With cfg["keep_every"] = N, a training can no longer end in a state that is worse than one
    it had before. After every N steps and after the last step, the model is saved to
    run_dir/checkpoints/step_<steps done>.pt and checked: `check` is a function that takes the
    model and returns its accuracy at the training lengths (run.py passes check_accuracy of
    evaluate.py). checks.csv lists the results. When this returns, the model holds the weights
    of the best check, the latest one if several are equally good, and not those of the last
    step. Returns None, or with keep_every: kept_step, check_accuracy (of the kept model) and
    last_check_accuracy (of the model after the last step)."""
    steps, interval, max_digits = cfg["steps"], cfg["curriculum_interval"], cfg["max_digits"]
    hold_loops = cfg.get("hold_loops", 0)  # 0 = the loss of Fan et al.
    stop_loops = cfg.get("stop_loops", 0)  # 0 = no stop loss
    own_stop_loops = cfg.get("own_stop_loops", 0)  # 0 = each example is read at the task's loop count
    loop_cost = cfg.get("loop_cost", 0.0)  # 0 = loops are free
    wrong_stop_cost = cfg.get("wrong_stop_cost", 0.0)  # 0 = a closed gate on a wrong answer costs nothing more
    keep_every = cfg.get("keep_every", 0)  # 0 = no checks: the model of the last step is the result
    if own_stop_loops and (hold_loops or stop_loops):
        raise ValueError("own_stop_loops reads each example where its own gate closes. hold_loops and "
                         "stop_loops use the task's loop count and cannot be combined with it.")
    if loop_cost and not own_stop_loops:
        raise ValueError("loop_cost is a cost on the loops before the model's own stop. It needs own_stop_loops.")
    if wrong_stop_cost and not own_stop_loops:
        raise ValueError("wrong_stop_cost is a cost on a closed gate while the answer is wrong, for a model that "
                         "is read at its own stop. It needs own_stop_loops.")
    if keep_every and check is None:
        raise ValueError("keep_every needs a check: a function that returns the model's accuracy.")
    extra_loops = max(hold_loops, stop_loops)
    decay_start = decay_start_step(interval, max_digits)
    checks = []  # with keep_every: (steps done, accuracy) of every check
    if keep_every:
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        (run_dir / "checks.csv").write_text("step,accuracy\n")

    model.train()
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps - decay_start), eta_min=0.0)
    ema = [p.detach().clone() for p in parameters] if cfg["ema"] else None

    with open(run_dir / "train_log.csv", "w", newline="") as log_file:
        log = csv.writer(log_file)
        # With the stop loss, "loss" is the sum and two more columns hold its parts. With the loss
        # at the own stop, two more columns say how many gates closed and at which loop on average.
        # With a loop cost or a cost of a wrong stop, "loss" is again the sum: the answer loss
        # follows, then the loops used and the value of wrong_stop.
        more_columns = ["answer_loss", "stop_loss"] if stop_loops else ["closed", "stop_loop"] if own_stop_loops else []
        more_columns += ["answer_loss"] if loop_cost or wrong_stop_cost else []
        more_columns += ["loops_used"] if loop_cost else []
        more_columns += ["wrong_stop"] if wrong_stop_cost else []
        log.writerow(["step", "loss", "max_digits", "lr", "grad_norm", "grad_norm_max"] + more_columns)
        grad_norm_max = 0.0  # the largest gradient norm since the last row of the log

        for step in range(steps):
            current_max = max_digits_at(step, interval, max_digits)
            batch = task.make_batch(cfg["batch_size"], 1, current_max).to(device)
            lr = optimizer.param_groups[0]["lr"]

            more = {}  # the values of more_columns, as tensors
            if own_stop_loops:
                # No loop count from the task: every example gets the same number of loops.
                output = model(batch.x, n_loops=own_stop_loops)
                loss, more["closed"], more["stop_loop"] = loss_at_own_stop(output.logits, output.gate, batch)
                if loop_cost or wrong_stop_cost:
                    if not output.gate.requires_grad:
                        raise ValueError("The loop cost and the cost of a wrong stop train the model through its "
                                         "gate values, and this model has no gate values during training.")
                    more["answer_loss"] = loss
                if loop_cost:
                    # A share of the loops the step ran, so that loop_cost is the price of using all of them.
                    more["loops_used"] = loops_used(output.gate, batch).mean()
                    loss = loss + loop_cost * more["loops_used"] / own_stop_loops
                if wrong_stop_cost:
                    more["wrong_stop"] = wrong_stop(output.logits, output.gate, batch)
                    loss = loss + wrong_stop_cost * more["wrong_stop"]
            else:
                # The original runs two more loops than needed; they get no gradient, so we skip them.
                output = model(batch.x, n_loops=int(batch.n_loops.max()) + extra_loops)
                loss = loss_at_own_loop(output.logits, batch, hold_loops)
            if stop_loops:
                if not output.gate.requires_grad:
                    raise ValueError("The stop loss trains a gate to close, and this model has no gate to train.")
                more["answer_loss"], more["stop_loss"] = loss, stop_loss(output.gate, batch)
                loss = more["answer_loss"] + STOP_WEIGHT * more["stop_loss"]
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP).item()  # the norm before clipping
            grad_norm_max = max(grad_norm_max, grad_norm)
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
                parts = {name: more[name].item() for name in more_columns}
                log.writerow([step, f"{loss.item():.6e}", current_max, f"{lr:.6e}", f"{grad_norm:.6e}",
                              f"{grad_norm_max:.6e}"] + [f"{value:.6e}" for value in parts.values()])
                log_file.flush()
                print(f"step {step:6d}  loss {loss.item():.4f}  max_digits {current_max:2d}  lr {lr:.2e}"
                      + "".join(f"  {name} {value:.4f}" for name, value in parts.items()), flush=True)
                if wandb.run is not None:
                    wandb.log({"loss": loss.item(), "lr": lr, "max_digits": current_max, "grad_norm": grad_norm,
                               "grad_norm_max": grad_norm_max, **parts}, step=step)
                grad_norm_max = 0.0

            done = step + 1
            if keep_every and (done % keep_every == 0 or done == steps):
                if ema is not None:  # save and check what this function would return now: the EMA weights
                    exchange(parameters, ema)
                torch.save(model.state_dict(), run_dir / "checkpoints" / f"step_{done}.pt")
                checks.append((done, check(model)))
                if ema is not None:
                    exchange(parameters, ema)
                with open(run_dir / "checks.csv", "a") as checks_file:
                    checks_file.write(f"{done},{checks[-1][1]:.4f}\n")
                print(f"check after step {done}: {100 * checks[-1][1]:.1f}% at the training lengths", flush=True)
                if wandb.run is not None:
                    wandb.log({"check_accuracy": checks[-1][1]}, step=step)

    if ema is not None:
        with torch.no_grad():
            for average, p in zip(ema, parameters):
                p.copy_(average)
    if keep_every:
        kept_step, accuracy = max(checks, key=lambda c: (c[1], c[0]))  # the best check; the latest among equals
        model.load_state_dict(torch.load(run_dir / "checkpoints" / f"step_{kept_step}.pt", map_location=device))
        return {"kept_step": kept_step, "check_accuracy": accuracy, "last_check_accuracy": checks[-1][1]}
