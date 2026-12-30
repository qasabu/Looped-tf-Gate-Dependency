# Binary sum with looped transformers: stopping, stability and length extrapolation

Working notes, December 2026 (branch `binary-sum-window`). Everything here can be reproduced with the
commands in the last section. Numbers are exact-match accuracy in %, unless stated otherwise.

## 1. The question

Fan et al. ("Looped Transformers for Length Generalization", ICLR 2025, arXiv 2409.15647) train a looped
transformer that extrapolates to longer inputs, but they read the answer at the loop T(n) that the task
assigns (the "oracle"). For binary sum T(n) = n. In a realistic setting nobody tells the model n, so
the model has to know by itself when it is done. Our question: can a looped transformer on binary sum
count correctly beyond the training lengths **and** keep its answer stable, so that a rule without
the oracle can read it?

## 2. Setup and definitions

**Model** (`looped/model.py`, `looped/block.py`). One shared block (2 GPT-2 layers, d_model 256,
16 heads, no position encoding) applied repeatedly with input injection:

    h_0 = 0,    h_k = Stack(h_{k-1} + e),    logits_k = ReadOut(h_k)

Gate `none` is exactly the paper's model (`h_k` is the proposal). Other gates mix
`h_k = (1 - z) h_{k-1} + z * proposal`.

**Task** `binary_sum` (`looped/tasks/binary_sum.py`). Input: n bits, then `=`, then padding.
Target: the number of ones in binary, least significant bit first, written from the `=` row on,
then padding. Training lengths 1-19 (curriculum, +1 length every 500 steps), test lengths 1-40,
paper test length 24. Exact match over all answer and padding rows.

**Loops.** T(n) = n. Evaluation runs 2T(n) loops.

**Stopping rules** (`looped/evaluate.py`):

| rule | reads the answer at |
|---|---|
| oracle | loop T(n) (needs n) |
| converged | first loop whose relative update `||h_k - h_{k-1}|| / ||h_{k-1}||` (mean over answer rows) is below 1e-3 |
| batch_confidence | one loop for the whole test batch: the most confident on average (the paper's rule with B = N_test) |
| example_confidence | each example's most confident loop (the paper's rule with B = 1) |

Confidence = cross-entropy of the output against its own argmax.

**Training options** (all ours, not in the paper):

- `HOLD=H`: loss = mean of the cross-entropy at loops T(n), T(n)+1, ..., T(n)+H. The model must keep its answer.
- `WINDOW=W`: a row attends only to itself and the W-1 rows before it (plus a learned "empty" row before the start). With 2 layers and W = 2, information moves at most 2 rows per loop.
- `WINDOW=learn<W>`: each head learns its own window width and edge softness (starts at W).
- `PROGRESS=P` (new, not yet run on the GPU): the progress loss, see section 9.

**Two measures** (`analysis/stability_vs_counting.py`):

- **C (counting)** = accuracy at loop T(n) (the oracle accuracy).
- **S (stability)** = share of examples whose answer at loop 2T(n) equals the answer at loop T(n),
  whether right or wrong.

Both lie in [0, 1], so 0 <= S + C <= 2.

## 3. Runs

All runs: task binary_sum, gate none, WINDOW=2.

| folder under `results/` | training | seeds | where |
|---|---|---|---|
| `window_2/` | paper's loss, 100,001 steps | 1 | earlier run |
| `steps_30000_window_2/` | paper's loss, 30,000 steps | 3 | cluster job 20330 (2 h 21 min) |
| `steps_30000_hold_10_window_2/` | HOLD=10, 30,000 steps | 3 | cluster job 20186 (3 h 43 min) |
| `steps_30000_hold_2_window_2/` | HOLD=2, 30,000 steps | 3 | cluster job 20385 (about 2 h 35 min) |

## 4. Results by stopping rule

Mean over seeds (per seed for HOLD=2, whose seeds differ a lot).

| run | rule | 19 | 24 | 30 | 35 | 40 |
|---|---|---|---|---|---|---|
| no HOLD, 30k | oracle | 100 | 100 | 99 | 96 | 93 |
| | converged | 0 | 0 | 0 | 0 | 0 |
| no HOLD, 100k | oracle | 100 | 99 | 97 | - | 94 |
| | converged | about 45 at all lengths | | | | |
| HOLD=10 | oracle | 100 | 96 | 69 | 36 | 12-13 |
| | converged | 100 | 96 | 68 | 34 | 10-11 |
| HOLD=2 seed 0 | oracle | 100 | 100 | 90 | 74 | 64 |
| | converged | 99 | 84 | 48 | 48 | 55 |
| HOLD=2 seed 1 | oracle | 100 | 99 | 84 | 75 | 62 |
| | converged | 47 | 26 | 23 | 31 | 28 |
| HOLD=2 seed 2 | oracle | 100 | 95 | 49 | 17 | 5 |
| | converged | 76 | 35 | 10 | 1 | 1 |

Both confidence rules are weak for every trained model (mostly 0 beyond the training lengths).

**Finding 1.** Without HOLD the model counts correctly far beyond training (93% at 40 bits) but only
at exactly loop T(n): one or two loops later the answer is gone (about 0% from T+2). The state never
settles, so "converged" gets 0%.

**Finding 2.** With HOLD=10 the answer stays fixed after it appears, so "converged" is as good as the
oracle, but counting beyond the training lengths drops (12% at 40 bits). The runs with and without
HOLD differ only in HOLD, so HOLD causes the drop, not the shorter training.

**Finding 3.** HOLD=2 lies in between on both, with large seed differences.

## 5. Analyses of the trained models (CPU only, seed 0 unless stated)

### 5.1 When does the answer appear? (`analysis/finish_loop.py`)

For each example: `first_right` (first loop with the right answer) and `right_from` (first loop from
which it stays right).

- **No HOLD:** every example becomes right at exactly loop T(n), whatever the input (all correlations
  about 0). Right at T: 100 / 100 / 99 / 91% at 19 / 24 / 30 / 40 bits; right at the last loop: 0%.
  The model times its answer by n.
- **HOLD=10:** the answer arrives earlier and gradually; `right_from` correlates with the distance of
  the **first one** from `=` (about +0.5 to +0.6), not with the last one.

  | distance of the first one from `=` | 17-19 | 21-24 | 29-30 | 37-40 |
  |---|---|---|---|---|
  | median `right_from` | 14 | 19 | 25 | 34 |

  So the model finishes when the information of the farthest one has arrived (about 0.85 loops per bit).
  Wrong examples have more ones: 18.0 vs 11.9 (n = 24), 18.3 vs 14.0 (n = 30), 20.7 vs 15.6 (n = 40).

### 5.2 Does the state know when it is done? (`analysis/probe_done.py`, no-HOLD model)

A probe on the state (+ proposal, MLP) that predicts "this loop is T(n)":

- balanced accuracy 0.95 at n = 10, 0.90 at n = 40;
- as a stopping rule it stops too early:

  | n | 10 | 15 | 20 | 25 | 30 | 40 |
  |---|---|---|---|---|---|---|
  | stops at exactly T(n) | 29% | 14% | 6% | 1% | 0% | 0% |
  | median stop loop | 10 | 13 | 17 | 20 | 23 | 27 |

- controls: a probe on the loop number alone always stops at 10; a probe on the input alone is at chance.

**Finding 4.** The no-HOLD state has a rough sense of progress but no exact "done" marker, so a stop
gate added to this model would likely fail.

### 5.3 What do the wrong answers look like? (`analysis/wrong_answers.py`)

- **HOLD=10, read at the last loop:** 96-100% of wrong answers are too low (n = 24: median -2;
  n = 40: median -4). The predicted count has a **ceiling near 17**:

  | true count (n = 40) | 14 | 16 | 17 | 18 | 19 | 20-27 |
  |---|---|---|---|---|---|---|
  | most common answer | 14 | 16 | 17 | 16 | 17 | 16 or 17 |

  Error rate by true count at n = 40: 0% (8-11), 20% (12-15), 79% (16-19), 99% (20-23), 100% (24+).
- **No HOLD, read at T(n):** no ceiling; counts 20-27 are about 90% right; the rare errors are scattered
  single-bit errors (-4, +1, -1, -8).
- **HOLD=2, n = 40, read at T(n):** seed 0 66% right, errors mostly off by exactly 8 (one wrong bit),
  counts 24-27 86% right (no ceiling); seed 1 64% right, fails from about count 24; seed 2 5% right.
- **Training frequencies** (estimated from the generator, not counted in the runs): in 30k steps a count
  of 16 appears about 190 times, 17 about 30 times, 18 a few times, 19 almost never.

**Finding 5.** The HOLD=10 model fails because its count is capped near the largest count that is
common in training, not because it stops too early. Its timing ("done when the first one has
arrived") is right; its counting is not.

**Explanation (hypothesis, not tested):** to keep an answer, the model needs a resting state (fixed
point) for each count; HOLD trains such states only for counts it sees. The no-HOLD model needs no
resting states and learns a counting rule that extends to unseen counts.

### 5.4 When does the state settle? (`analysis/settle_loop.py`, HOLD=10)

| n | answer right from (median) | state settles (median) | gap | share that settles at all |
|---|---|---|---|---|
| 19 | 14 | 27 | +13 | 99% |
| 24 | 18 | 33 | +14 | 92% |
| 30 | 24 | 42 | +18 | 67% |
| 40 | 32 | 49 | +23 | 41% |

The state never settles before the answer is right (0% at every length), so "converged" is safe but
late: the read-out is fixed about 13 loops before the state stops moving. A rule that watches the
answer instead of the state ("stop when the output has not changed for k loops") would be earlier.

## 6. The hypothesis: stability against counting

**User's hypothesis (stated 29 Dec 2026).** For looped transformers on tasks where one bit changes the
answer (parity, binary sum, ...), stability and length extrapolation trade off:

    strong form:  S + C ≈ k  (a constant)
    weak form:    S + C <= k  (a limit; more of one restricts the other)

Disproved by: one model with high S and high C at long lengths.

**Test** (`analysis/stability_vs_counting.py`, 500 examples per length, all trained models):

| run | seed | C at 40 | S at 40 | S + C at 40 | S + C at 24 |
|---|---|---|---|---|---|
| no HOLD, 30k | 0 / 1 / 2 | 91 / 93 / 93 | 0 / 0 / 0 | 0.91-0.93 | 1.00 |
| no HOLD, 100k | 0 | 92 | 32 | 1.24 | 1.48 |
| HOLD=2 | 0 / 1 / 2 | 67 / 68 / 5 | 82 / 36 / 38 | 1.49 / 1.05 / 0.43 | 1.81 / 1.28 / 1.32 |
| HOLD=10 | 0 / 1 / 2 | 17 / 14 / 10 | 97 / 92 / 32 | 1.14 / 1.06 / 0.42 | 1.96 / 1.95 / 1.85 |
| **hand-built (section 7)** | - | **100** | **100** | **2.00** | **2.00** |

Highest S + C of a trained model: 1.96 at 24 bits, 1.73 at 30, 1.49 at 40.

**Verdict for trained models.**

1. The strong form is false: S + C ranges from 0.4 to almost 2 and depends on seed, length and
   training length.
2. The weak form fits: at 40 bits no trained model has S > 0.85 and C > 0.7; the best ones form an
   edge from (S 0, C 0.93) over (0.32, 0.92) and (0.82, 0.67) to (0.97, 0.17).
3. The edge tightens with length: at 24 bits there is almost no trade-off.
4. The edge depends on training: the 100k model, trained exactly like the 30k no-HOLD models but
   longer, keeps its answer for 32-50% of examples at the same C.

**Verdict overall.** The hand-built model reaches S + C = 2 at every length, so the limit is not a
property of the task or the architecture. It is a property of how these models are trained.

## 7. Hand-built model (`analysis/construct_counter.py`)

The project's `LoopedTransformer` (gate none, WINDOW=2, d_model 256, 2 layers, 16 heads) with every
weight set by hand, no training.

**Algorithm: a systolic counter.** Every layer is one step:

1. **Bits move:** in the first step each bit row loads its bit; afterwards each bit row takes the
   value of the row before it, so the bits move one row per layer (2 rows per loop) toward `=`.
2. **Counter:** the `=` row and the rows after it hold the binary count, digit j in row n + j. Each
   counter row adds its incoming value (a counted one, or a carry) to its digit:

       d <- d xor in,    carry out <- d and in

   Carries move one row per layer. This conserves the represented value at every step.
3. **Digit or padding:** a flag `f <- f or in` records that a carry ever reached the row, which means
   count >= 2^j; the row shows its digit if f is set and padding otherwise.
4. **Done:** the empty row before the sequence carries a marker. It moves with the first bit (the one
   farthest from `=`), so when it reaches `=`, every one has been counted; it then moves along the
   counter rows at the speed of the carries, so no carry arrives after it. Until the marker arrives, a
   counter row flips a "busy" feature once per loop (only in the first layer, otherwise it would flip
   back within the loop). After the marker has passed every row nothing changes: a fixed point.
   A done row shows its token with a larger logit, so the confidence rules see the end too.

**How the network implements it.**

- **Attention:** all query and key weights 0, so the window-2 softmax gives row i the mean of rows i-1
  and i; the MLP recovers the neighbour's value as `in = 2 * mean - own`. No position encoding needed.
- **MLP = lookup table:** per combination of binary inputs (row type, incoming value, marker, digit,
  flag, done, busy), two GELU neurons form a step
  `clamp(a, 0, 1) = relu(a) - relu(a - 1)` with `a = SNAP * (z - 1/2) + 1/2`, which is exactly 1 for
  that combination and 0 otherwise; it writes new value - old value. Old values are removed exactly
  with `gelu(x) - gelu(-x) = x`. The step snaps every value back to 0 or 1 in each layer; without it,
  small errors grew and the state fell apart after 4 loops.
- **LayerNorm as a fixed scale:** each feature is stored as +v and -v (row mean 0), and large constant
  anchor features (size 100) from the embedding bias keep the standard deviation almost constant; the
  LayerNorm weights undo that scale.
- Uses about 30 of 256 dimensions and about 220 of 1,024 MLP neurons per layer.

**Results** (project evaluation, 100 examples per length):

| | oracle | converged | batch_confidence | example_confidence |
|---|---|---|---|---|
| lowest accuracy over lengths 1-40 | 100 | 100 | 100 | 100 |

C = S = 100% at 24, 30, 40, 60 and 100 bits. The answer is complete and frozen at about loop
n/2 + 5 (bits arrive 2 rows per loop, then the marker passes the rows after `=`).

**Why it extrapolates:** every rule is local and identical for every row and step, and depends on
neither n, the row number nor the loop number; larger counts use more rows running the same rule;
stopping is tied to an event (the marker arrives), not to a loop count.

**Limits:** at most 9 counter rows (the task's padding), so counts up to about 500; it needs about
n/2 + 5 loops; tested up to 100 bits.

**What failed on the way:** (1) linear (non-snapping) neurons let errors grow; (2) without the busy
signal "converged" stopped during runs of zeros (7% at 40 bits); (3) flipping busy in both layers
cancelled within a loop.

**Caveat:** this shows that the weights exist, not that training finds them.

## 8. Related work (searched 30 Dec 2026)

Verified by reading the papers (partly from summaries of long pages; check numbers before citing):

- **Fan et al. 2025** (arXiv 2409.15647). Training needs T(n) ("Section 4.1: T(n) ... is available in
  the training data"). Section 6.4 and Appendix B: for "tasks without the converging behavior (Parity
  and Binary Sum), per sampler stopping criterion does not work as well as using B=N_test." Their
  limitation (Section 7): "our step-dependent supervision requires the ground-truth number of steps in
  the training data". No text says accuracy falls after T(n) loops.
- **PAR, Wang et al. 2026** (arXiv 2610.27628, S5/A5 state tracking, a looped Qwen2.5-0.5B). The closest
  to our trade-off: a "hold" variant that trains the core to keep its state after completion "severely
  harms extrapolation: accuracy collapses below 1% at 16x"; the authors explain it as "conflicting
  objectives; an independent completion read-out avoids this competition". Also: "Forced-depth models
  answer correctly at R=L but degrade rapidly thereafter." They stop with a learned halting read-out
  (92.9% at 512 moves without the length). **So the HOLD trade-off itself is already reported, on S5
  state tracking, not on parity or binary sum, and not as S + C.**
- **Movahedi et al. 2026, "Fixed-Point Reasoners"** (arXiv 2606.18206, NeurIPS 2026; Marcel's OWNSTOP
  follows it). Halts when the state reaches a fixed point. "While a contractive map guarantees
  convergence, an excessively contractive one severely limits expressivity", where expressivity is the
  longest length with > 90% accuracy on A5. A second form of the trade-off; no parity or counting.
- **Labovich 2026, "Stability and Generalization in Looped Transformers"** (arXiv 2604.15259, NeurIPS
  2026). Fixed-point framework (attractivity, input-dependence, geometry); recall (input injection) plus
  outer normalization gives attractive, input-dependent fixed points. Argues stability **helps**
  extrapolation; prefix sums (cumulative parity), train 32 bits, test 512. Trains with N loops without
  gradient and K with gradient, the same progress loss as our `PROGRESS`.
- **Anil et al. 2022, "Path Independent Equilibrium Models Can Better Exploit Test-Time Computation"**
  (arXiv 2211.09961, NeurIPS 2022). Models whose fixed point does not depend on the starting state
  improve with more test-time iterations and extrapolate better; path-dependent ones degrade when run
  longer than in training. Stability and extrapolation go together.
- **Bansal et al. 2022, "End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation
  Without Overthinking"** (arXiv 2202.05826, NeurIPS 2022). Recurrent networks with recall and
  progressive training: stable and extrapolating (prefix sums, mazes 9x9 to 201x201).
- **Kuo et al. 2026** (arXiv 2606.29983): random loop depth around n, or learned (RL) halting; addition,
  Dyck, copy, unique set; not parity.

From memory, not checked in this search: Delétang et al. 2023 (LSTMs solve parity/counting, transformers
fail), Hahn & Rofin 2024 (sensitivity explains why parity is hard for transformers), Giannou et al. 2023
(looped transformers as programmable computers), PonderNet (Banino et al. 2021).

**Where this project stands.**

- The trade-off "training for a stable answer costs extrapolation" is already reported (PAR, and as
  contraction vs expressivity in Fixed-Point Reasoners). New here, as far as we found: it on parity-type
  counting (binary sum), its mechanism (a count ceiling near the largest common training count), the
  S-C measurement, and a hand-built model in the same architecture showing S = C = 1 with an
  oracle-free stop.
- Other work (Anil, Bansal, Labovich) finds stability and extrapolation going together, with training
  that does not tie the answer to a loop count. That points to the training as the cause, matching the
  hand-built result.

## 9. Next experiments

1. **Progress loss** (`PROGRESS=P`, implemented, tested on CPU, not run on the GPU). Each step: s random
   loops without gradient (0 .. largest T(n) of the batch), then training continues from that state, and
   each example is read once at loop `max(T(n), s + 1) + u`, u in 0..P. Planned: `PROGRESS=10` and
   `PROGRESS=2`, WINDOW=2, 3 seeds, 30k steps (about 7-9 GPU hours). Caveat: on average it asks for
   about what HOLD asks; the difference is that the early loops get no gradient.
2. **Separate completion read-out** (PAR's fix): keep the paper's loss for the answer and learn a halting
   signal on the side, instead of forcing the core to a fixed point.
3. **High-count training data** with HOLD=10: does the ceiling near 17 move? (small change to the data
   generator, about 4 GPU hours)
4. **Start from the hand-built weights** and train with the paper's loss and with HOLD: does training
   keep the solution or move away from it? (CPU or under 1 GPU hour)
5. **Answer-based stopping rule:** stop when the output has not changed for k loops (CPU only).
6. **More seeds and HOLD values** (1, 4) to draw the S-C edge reliably; the same on parity.
7. **Marcel's OWNSTOP/fixed_point runs** on binary sum, for a second training method.

## 10. Files and commands

| what | file | command |
|---|---|---|
| all runs in one figure | `analysis/plot_all_runs.py` -> `results/all_runs_binary_sum.png` | `uv run --extra cpu python -m analysis.plot_all_runs --task binary_sum` |
| S against C | `analysis/stability_vs_counting.py` -> `results/stability_vs_counting_binary_sum.{csv,png}` | `... -m analysis.stability_vs_counting --task binary_sum` (`--plot-only` redraws) |
| arrival loop | `analysis/finish_loop.py` | `... -m analysis.finish_loop --results results/steps_30000_hold_10_window_2` |
| done probe | `analysis/probe_done.py` | `... -m analysis.probe_done --results results/steps_30000_window_2 ...` |
| wrong answers | `analysis/wrong_answers.py` | `... -m analysis.wrong_answers --results <folder> [--at T]` |
| settle loop | `analysis/settle_loop.py` | `... -m analysis.settle_loop --results <folder>` |
| hand-built model | `analysis/construct_counter.py` -> `results/construct_counter.json` | `... -m analysis.construct_counter` |
| runs on the cluster | | `make cluster-run TASK=binary_sum GATE=none SEEDS=3 STEPS=30000 WINDOW=2 HOLD=10 TIME=05:00:00` |

Tests: `tests/test_counter_construction.py`, `tests/test_progress_loss.py`,
`tests/test_learned_window.py`; `make smoke` runs all of them.
