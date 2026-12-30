"""Does the state of a trained model know that the task is finished?

Loads <results>/<task>/<gate>/seed<k>/model.pt (results/ unless --results names another folder,
such as results/steps_30000_window_2), records the state after every loop 1..2T(n), and
trains probes to predict "loop >= T(n)". Probes train on the training lengths and are tested on
fresh examples of those lengths and on longer inputs. Nothing in the model is trained.

The probe reads one row, the "=" row, which holds the (first) answer digit. Its inputs mirror
the gates: state, input, step, state + input, state + proposal (the state one loop later).

    uv run --extra cpu python -m analysis.probe_done --task parity --gate none --seed 0
    uv run --extra cpu python -m analysis.probe_done --task binary_sum --results results/steps_30000_window_2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from looped.model import LoopedTransformer
from looped.tasks import TASKS, make_test_batch


@torch.no_grad()
def record(model, task, n_digits, n_samples):
    """Features and labels at the "=" row for one length, each shaped (2T, n_samples, ...)."""
    batch = make_test_batch(task, n_samples, n_digits)
    T = int(batch.n_loops[0])
    seen, forward = [], model.gate.forward

    def spy(h_prev, proposal, x_emb, step):
        z = forward(h_prev=h_prev, proposal=proposal, x_emb=x_emb, step=step)
        h_new = proposal if z is None else (1 - z) * h_prev + z * proposal
        seen.append((h_new[:, n_digits], proposal[:, n_digits], x_emb[:, n_digits]))
        return z

    model.gate.forward = spy
    try:
        logits = model(batch.x, n_loops=2 * T + 1).logits  # one extra loop for the last proposal
    finally:
        model.gate.forward = forward

    state = torch.stack([s for s, _, _ in seen])
    proposal = torch.stack([p for _, p, _ in seen])
    emb = torch.stack([e for _, _, e in seen])
    mask = batch.mask == 1
    correct = ((logits.argmax(-1) == batch.y) | ~mask).all(-1)
    loops = torch.arange(1, 2 * T + 1)
    step = loops.float()[:, None, None].expand(-1, n_samples, 1)
    features = {
        "input": emb[:-1],
        "step": step,
        "state": state[:-1],
        "state+input": torch.cat([state[:-1], emb[:-1]], -1),
        "state+proposal": torch.cat([state[:-1], proposal[1:]], -1),
    }
    done = (loops >= T).float()[:, None].expand(-1, n_samples)
    return {"T": T, "features": features, "done": done, "correct": correct[:-1]}


class Probe(nn.Module):
    def __init__(self, x, hidden):
        super().__init__()
        self.register_buffer("mean", x.mean(0))
        self.register_buffer("std", x.std(0).clamp_min(1e-3))
        d = x.shape[-1]
        self.net = nn.Linear(d, 1) if hidden == 0 else nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).squeeze(-1)


def fit(data, name, hidden, steps=3000):
    x = torch.cat([d["features"][name].flatten(0, 1) for d in data])
    y = torch.cat([d["done"].flatten() for d in data])
    # Every length counts the same, and so do "done" and "not done" within a length.
    w = []
    for d in data:
        share = d["done"].mean()
        w.append(torch.where(d["done"] == 1, 0.5 / share, 0.5 / (1 - share).clamp_min(1e-9)).flatten()
                 / d["done"].numel())
    w = torch.cat(w)
    probe = Probe(x, hidden)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.multinomial(w, 1024, replacement=True)
        loss = F.binary_cross_entropy_with_logits(probe(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return probe


@torch.no_grad()
def score(probe, d, name):
    says_done = probe(d["features"][name]) > 0            # (2T, N)
    done, T = d["done"] == 1, d["T"]
    balanced = 0.5 * (says_done[done].float().mean() + (~says_done[~done]).float().mean())
    first = torch.where(says_done.any(0), says_done.float().argmax(0), len(says_done) - 1)
    return {
        "balanced_accuracy": balanced.item(),             # 0.5 = chance
        "stops_at_T": (first + 1 == T).float().mean().item(),
        "median_stop": (first + 1).float().median().item(),
        "answer_accuracy": d["correct"][first, torch.arange(len(first))].float().mean().item(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="parity", choices=list(TASKS))
    p.add_argument("--gate", default="none")
    p.add_argument("--seed", type=int, default=0, help="seed of the trained model")
    p.add_argument("--results", type=Path, default=Path("results"),
                   help="the results folder of the run, e.g. results/steps_30000_window_2")
    p.add_argument("--probe-seeds", type=int, default=3)
    p.add_argument("--samples", type=int, default=128, help="examples per length")
    p.add_argument("--test-lengths", type=int, nargs="+", default=[10, 15, 20, 24, 30, 40])
    p.add_argument("--out", type=Path, default=None, help="also write the scores to this JSON file")
    a = p.parse_args()

    run = a.results / a.task / a.gate / f"seed{a.seed}"
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    task = TASKS[a.task]
    model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, gate=a.gate, **cfg["model"])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    model.eval()

    rows = []
    for s in range(a.probe_seeds):
        torch.manual_seed(s)
        np.random.seed(s)
        # Length 1 has no "not done" loop, so start at 2.
        train = [record(model, a.task, n, a.samples) for n in range(2, cfg["train"]["max_digits"] + 1)]
        test = {n: record(model, a.task, n, a.samples) for n in a.test_lengths}
        for name in train[0]["features"]:
            for hidden in (0, 128):
                probe = fit(train, name, hidden)
                for n, d in test.items():
                    rows.append({"probe_seed": s, "input": name, "probe": "mlp" if hidden else "linear",
                                 "length": n, **score(probe, d, name)})
        print(f"probe seed {s} done", flush=True)

    for metric in ("balanced_accuracy", "stops_at_T", "median_stop", "answer_accuracy"):
        print(f"\n{metric}: mean over probe seeds [min-max]; training lengths end at {cfg['train']['max_digits']}")
        print(f"{'probe':24}" + "".join(f"{'n=' + str(n):>18}" for n in a.test_lengths))
        for name in train[0]["features"]:
            for kind in ("linear", "mlp"):
                cells = []
                for n in a.test_lengths:
                    v = [r[metric] for r in rows if (r["input"], r["probe"], r["length"]) == (name, kind, n)]
                    cells.append(f"{np.mean(v):.2f} [{min(v):.2f}-{max(v):.2f}]")
                print(f"{name + ' ' + kind:24}" + "".join(f"{c:>18}" for c in cells))
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
