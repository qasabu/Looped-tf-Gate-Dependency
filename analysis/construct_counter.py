"""A hand-built binary_sum model: the project's LoopedTransformer (gate none, WINDOW=2, d_model 256,
2 layers, 16 heads, as in configs/binary_sum.yaml) with every weight set by hand, no training.

It shows that this architecture can count at any length AND keep its answer AND tell when it is done:
after the last one has been counted the state stops changing, so the answer at loop 2T(n) is the
answer at loop T(n), and the stopping rule "converged" (stop when the state stops changing) reads it.

The algorithm is a systolic counter. Every layer is one step of it:
  - each row has a value `out` that the next row reads (attention, window 2);
  - bit rows: in the very first step a bit row loads its own bit into `out`; after that it passes on
    the `out` of the row before it, so the bits move one row to the right per layer;
  - the "=" row and the rows after it hold the binary count, digit j in row n + j (least significant
    first, as the answer is written). Each counter row adds its incoming value (a counted one, or a
    carry from the row before) to its digit d: d <- d xor in, and passes the carry d and in on as
    its `out`. A flag f remembers that a carry (or a one) ever arrived, which means count >= 2^j:
    the row shows its digit if f is set and padding otherwise.
  - "done": a marker `sent` starts at the row before the sequence and moves with the first bit. When
    it reaches a counter row, all ones have arrived there, and no carry can come after it (carries
    and the marker move at the same speed). The row is then done and passes the marker on. Until
    then a counter row flips a `tick` feature in every step, so its state keeps changing while
    there is still work to come, even during a run of zeros, when the digits stay the same.
    (Only the first of the two layers flips it, so that it differs from one loop to the next.)
    A done row shows its token with a larger logit, so the confidence rules see the end too.
After the marker has passed every row, nothing changes any more: a fixed point.

How the architecture is used:
  - No position encoding is needed. Attention gives row i the mean of a feature over rows i-1 and i
    (all scores 0, so the window-2 softmax is uniform); the MLP gets in = 2 * mean - own value.
  - The MLP is a lookup table: per combination of its binary inputs, two GELU neurons make a step that
    is exactly 1 for this combination and 0 otherwise, and write new value - old value. Old values are
    removed exactly with gelu(x) - gelu(-x) = x. The step snaps values back to 0 or 1 in every layer,
    so small numerical errors never grow over the loops.
  - LayerNorm: every feature is stored twice, as +v and -v, so the mean of a row is 0; the other
    features are "anchors" of size +-ANCHOR, written by the embedding bias, which make the standard
    deviation almost constant. LayerNorm is then a fixed scale, which the LayerNorm weights undo.

    uv run --extra cpu python -m analysis.construct_counter
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from looped.evaluate import evaluate
from looped.model import LoopedTransformer
from looped.tasks import TASKS, make_test_batch
from looped.tasks.binary_sum import EQUALS, PAD

D_MODEL, N_LAYER, N_HEAD, WINDOW = 256, 2, 16, 2
HEAD_DIM = D_MODEL // N_HEAD
LAMBDA = 20.0      # neuron sharpness: gelu(LAMBDA * a) / LAMBDA is about max(a, 0) away from a = 0
SNAP = 4.0         # steepness of the step that snaps a neuron to exactly 0 or 1
ANCHOR = 100.0     # size of the anchor features that keep LayerNorm's scale fixed
LOGIT = 5.0        # read-out logit of the shown token; twice that once the row is done

# Feature indices. Each feature v at index i has its negative copy at i + PAIR.
STATE_NAMES = ["out", "digit", "flag", "started", "show0", "show1", "showpad",
               "sent", "done", "tick", "done0", "done1", "donepad"]
(OUT, DIGIT, FLAG, STARTED, SHOW0, SHOW1, SHOWPAD,
 SENT, DONE, TICK, DONE0, DONE1, DONEPAD) = range(len(STATE_NAMES))
STATE = list(range(len(STATE_NAMES)))           # what the state h keeps from loop to loop
MEAN, MEAN_SENT = len(STATE), len(STATE) + 1    # scratch: written by attention, removed by the MLP
PAIR = len(STATE) + 2
TOK0, TOK1, TOKEQ, TOKPAD = range(2 * PAIR, 2 * PAIR + 4)   # the input token, from e
CONTENT = list(range(2 * PAIR + 8))
ANCHORS = range(len(CONTENT), D_MODEL)
assert len(ANCHORS) % 2 == 0


def build() -> LoopedTransformer:
    task = TASKS["binary_sum"]
    model = LoopedTransformer(task.VOCAB_SIZE, task.EMBEDDING, D_MODEL, N_LAYER, N_HEAD, gate="none",
                              window=WINDOW)
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    with torch.no_grad():
        # Embedding: the token as a +-1 pair, and the anchors from the bias.
        for token, feature in ((0, TOK0), (1, TOK1), (EQUALS, TOKEQ), (PAD, TOKPAD)):
            model.read_in.weight[feature, token] = 1.0
            model.read_in.weight[feature + 4, token] = -1.0
        for k, i in enumerate(ANCHORS):
            model.read_in.bias[i] = ANCHOR if k % 2 == 0 else -ANCHOR
        # LayerNorm divides by about ANCHOR * sqrt(len(ANCHORS) / D_MODEL); its weight multiplies back.
        scale = ANCHOR * (len(ANCHORS) / D_MODEL) ** 0.5
        for block in model.stack.blocks:
            for ln in (block.ln_1, block.ln_2):
                ln.weight[CONTENT] = scale
            build_attention(block.attn)
            build_mlp(block, ticks=block is model.stack.blocks[0])
        model.stack.ln_f.weight[STATE + [i + PAIR for i in STATE]] = scale
        # Read-out: the shown token, with a larger logit once the row is done.
        for token, show, done in ((0, SHOW0, DONE0), (1, SHOW1, DONE1), (PAD, SHOWPAD, DONEPAD)):
            model.read_out.weight[token, show] = LOGIT
            model.read_out.weight[token, done] = LOGIT
    return model.eval()


def build_attention(attn):
    """All scores 0 (query and key 0), so row i averages rows i-1 and i. Head 0 carries `out` into
    MEAN, head 1 the marker `sent` into MEAN_SENT. The empty row before the start has out 0 and
    sent 1: the marker starts there."""
    for head, feature, scratch in ((0, OUT, MEAN), (1, SENT, MEAN_SENT)):
        attn.qkv.weight[2 * D_MODEL + head * HEAD_DIM, feature] = 1.0      # value
        attn.out.weight[scratch, head * HEAD_DIM] = 1.0
        attn.out.weight[scratch + PAIR, head * HEAD_DIM] = -1.0
    attn.empty[SENT] = 1.0


def bit_row_step(started, bit, incoming, sent_in) -> dict:
    return {OUT: incoming if started else bit, SENT: sent_in, STARTED: 1, SHOWPAD: 1}


def counter_row_step(incoming, sent_in, digit, flag, done, tick, ticks=True) -> dict:
    new_digit, new_flag, new_done = digit ^ incoming, flag | incoming, done | sent_in
    show0, show1, showpad = new_flag & (1 - new_digit), new_flag & new_digit, 1 - new_flag
    return {OUT: digit & incoming, DIGIT: new_digit, FLAG: new_flag, STARTED: 1,
            SHOW0: show0, SHOW1: show1, SHOWPAD: showpad,
            SENT: new_done, DONE: new_done, TICK: tick if new_done or not ticks else 1 - tick,
            DONE0: show0 & new_done, DONE1: show1 & new_done, DONEPAD: showpad & new_done}


# The binary inputs of the MLP as linear functions of the features.
INPUTS = {
    "bit_row": {TOK0: 1.0, TOK1: 1.0},
    "started": {STARTED: 1.0},
    "bit": {TOK1: 1.0},
    "incoming": {MEAN: 2.0, OUT: -1.0},            # 2 * mean(out of rows i-1, i) - out of row i
    "sent_in": {MEAN_SENT: 2.0, SENT: -1.0},
    "digit": {DIGIT: 1.0},
    "flag": {FLAG: 1.0},
    "done": {DONE: 1.0},
    "tick": {TICK: 1.0},
}
GROUPS = [  # (value of bit_row, the inputs the step uses, the step)
    (1, ["started", "bit", "incoming", "sent_in"], bit_row_step),
    (0, ["incoming", "sent_in", "digit", "flag", "done", "tick"], counter_row_step),
]


def build_mlp(block, ticks: bool):
    """ticks: whether `tick` flips in this layer. Only the first layer flips it: flipping in both
    would bring it back to the same value at the end of every loop."""
    w_in, b_in, w_out = block.mlp_in.weight, block.mlp_in.bias, block.mlp_out.weight
    neuron = 0

    def write(feature, value):  # the output column of the current neuron, as a +- pair
        w_out[feature, neuron] += value / LAMBDA
        w_out[feature + PAIR, neuron] -= value / LAMBDA

    # Remove the old value of every state feature and of the scratch: gelu(x) - gelu(-x) = x.
    for feature in STATE + [MEAN, MEAN_SENT]:
        for sign in (1.0, -1.0):
            w_in[neuron, feature] = sign * LAMBDA
            write(feature, -sign)
            neuron += 1

    # Per combination: z = 1 if the inputs are exactly this combination, else z <= 0. Two neurons
    # make the step clamp(a, 0, 1) = relu(a) - relu(a - 1) with a = SNAP * (z - 1/2) + 1/2.
    for row_type, names, step in GROUPS:
        for combo in itertools.product((0, 1), repeat=len(names)):
            values = {"bit_row": row_type, **dict(zip(names, combo))}
            coef, bias = torch.zeros(w_in.shape[1]), 1.0 - len(values)
            for name, want in values.items():
                sign = 1.0 if want else -1.0
                bias += 0.0 if want else 1.0
                for feature, c in INPUTS[name].items():
                    coef[feature] += sign * c
            outputs = step(**dict(zip(names, combo)), **({"ticks": ticks} if row_type == 0 else {}))
            for shift, sign in ((0.0, 1.0), (1.0, -1.0)):
                w_in[neuron] = SNAP * coef * LAMBDA
                b_in[neuron] = (SNAP * (bias - 0.5) + 0.5 - shift) * LAMBDA
                for feature, value in outputs.items():
                    if value:
                        write(feature, sign * value)
                neuron += 1
    assert neuron <= w_in.shape[0]


@torch.no_grad()
def stability(model, n: int, samples: int) -> dict:
    batch = make_test_batch("binary_sum", samples, n)
    T = int(batch.n_loops[0])
    logits = model(batch.x, n_loops=2 * T).logits
    mask = batch.mask == 1
    at_T, at_end = logits[T - 1].argmax(-1), logits[-1].argmax(-1)
    return {"C": ((at_T == batch.y) | ~mask).all(-1).float().mean().item(),
            "S": ((at_T == at_end) | ~mask).all(-1).float().mean().item(),
            "right_at_2T": ((at_end == batch.y) | ~mask).all(-1).float().mean().item()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--max-length", type=int, default=40)
    p.add_argument("--extra-lengths", type=int, nargs="+", default=[60, 100])
    p.add_argument("--out", type=Path, default=Path("results/construct_counter.json"))
    a = p.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    model = build()
    cfg = {"lengths": [1, a.max_length], "n_samples": a.samples, "batch_size": 100, "loop_factor": 2.0,
           "converge_eps": 1e-3, "paper_test_length": 24}
    metrics = evaluate(model, "binary_sum", cfg, max_train_digits=19, device="cpu")
    acc = metrics["accuracy"]
    print("length   " + "  ".join(f"{r:>18}" for r in acc), flush=True)
    for i, n in enumerate(metrics["lengths"]):
        if n in (1, 2, 3, 5, 10, 19, 24, 30, 35, 40) or n == a.max_length:
            print(f"{n:6}   " + "  ".join(f"{100 * acc[r][i]:17.1f}%" for r in acc))
    for rule, values in acc.items():
        print(f"{rule:>18}: lowest over lengths 1-{a.max_length} = {100 * min(values):.1f}%")

    measures = {}
    for n in [24, 30, 40] + a.extra_lengths:
        measures[n] = m = stability(model, n, a.samples)
        print(f"n = {n:3}: C {100 * m['C']:.1f}%  S {100 * m['S']:.1f}%  S + C = {m['S'] + m['C']:.2f}  "
              f"right at loop 2T {100 * m['right_at_2T']:.1f}%", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"evaluate": metrics, "stability": measures}, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
