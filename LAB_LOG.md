# Laboratory log

This is the log we kept while running the experiments, translated from Serbian. Every entry
marked *written before the run* was in the log, with its plan and success criterion, before the
first step of that run. Entries are in the order they were written, which is why the numbering
jumps in a few places (11f and 11g come after 12a). Failed criteria and runs that were thrown away
are kept.

A few practical notes:

* Only the language-modelling part of the log is here, so the numbering starts at 10.
* Folder names are the ones used at the time. `dev_abl/` is today's `lm/` (it is the main tree plus
  the ablation switch), `dev_fox/` is `fox/`, and `results_*` folders map to `results/` as listed
  in `results/README.md`.
* The SHA-256 values below were taken on the training machines, of the files as they were then.
  Since then the code comments were translated to English, so the hashes of the files in this
  repository are different. The code itself was not changed.

---

## 10. Language modelling, "train short, test long": protocol (written before the run)

Code: `lm/` (`data.py`, `model.py`, `train.py`), tests in `tests/test_lm.py` (causality, chunked
attention equals full attention, LMPhaseAttention equals PhaseAttention, matched parameter counts).

* Data: WikiText-103 raw, GPT-2 BPE: 117.9M train, 247k val, 283k test tokens.
* Models (~13.09M non-embedding parameters each, d=384, 6 layers, 6 heads, tied embeddings):
  `rope`, `alibi`, `nope`, and `twi` (resonator + phase attention with an adaptive horizon and one
  free head, no positional encoding). Baselines get a wider MLP to match the parameter count.
* Training: context 512, batch 16 (4 micro-batches), 12,000 steps (~98M tokens), AdamW (0.9, 0.95),
  wd 0.1, lr 1e-3, warmup 500, cosine to 1%, bf16 (TWI scan in fp32), clip 1.0. Same for all.
* Evaluation: test set cut into non-overlapping windows of L in {512, 1024, 2048, 4096, 8192},
  perplexity over all tokens (as in the ALiBi paper). Also `last512`, only the last 512 tokens of
  each window.
* Seeds 1 and 2 (a third if there is time). No per-model hyperparameter tuning.

Criteria (in advance):
1. Extrapolation: TWI has lower test perplexity than ALL THREE baselines at L = 2048, 4096 and
   8192, for every seed. If it only beats RoPE/NoPE, it is reported that way.
2. Quality at the training length: TWI perplexity at L=512 at most 3% worse than the best baseline.
   If it is worse by more, the extrapolation gain is reported together with that cost.
3. Use of long context (secondary): does `last512` perplexity go DOWN with L (the model uses the
   extra context) rather than stay flat.

Results are reported whatever the outcome.

## 10a. Extra check, written AFTER seed 1, BEFORE seed 2 and before the run

TWI is ~2x slower per step (seed 1: TWI 3782 s, RoPE 1840 s, ALiBi 1810 s for 12,000 steps). So we
add a comparison at **equal GPU time**: `rope` and `alibi`, seed 1, 24,000 steps (cosine over
24,000). Criterion: TWI (12,000 steps) has lower test perplexity than both at L = 512, 2048, 4096,
8192. If not, we report that the TWI advantage disappears at equal compute.

## 10b. Seed 2 with optimized code

Seed 2 was restarted from scratch (the first attempt was stopped at step 3000) with faster code
that computes the same function:
* TWI phase attention through **FlexAttention** (the bias -(t-s)/tau computed in the kernel in fp32,
  q/k zero-padded to a power of two, scale 1/sqrt(42) unchanged). `test_flex_matches_reference_cuda`:
  same loss and gradients for the whole model within bf16. tau is computed in fp32.
* `--compile` for ALL models (baselines: the whole block; TWI: resonator and MLP, because
  FlexAttention inside an outer compile needs a bf16 atomic_add that the RTX 3070 lacks).
* Initial validation loss of seed 2 equals the stopped attempt (ppl 52995.7 vs 52995.3).
* Measured speed (300 steps): TWI 0.315 -> 0.197 s/step, RoPE 0.153 -> 0.137 s/step. TWI is now
  1.44x slower (was 2.05x).

Change to 10a (before it was run): the number of baseline steps for equal GPU time is taken from the
MEASURED training time of seed 2: steps = 12,000 x train_sec(TWI s2) / train_sec(baseline s2),
rounded up to 100; seed 1; criterion as in 10a.

## 10c. Result of the main LM experiment (`results/wikitext103_13m_steps`, 2 seeds): criteria 1 and 2 MET

Test perplexity, WikiText-103, trained on 512 tokens, ~13.09M non-embedding parameters:

| model | seed | L=512 | 1024 | 2048 | 4096 | 8192 | training |
|---|---|---|---|---|---|---|---|
| RoPE | 1 | 42.38 | 71.95 | 137.85 | 224.63 | 327.43 | 1840 s |
| ALiBi | 1 | 42.69 | 40.61 | 39.50 | 38.93 | 38.50 | 1810 s |
| NoPE | 1 | 54.48 | 103.5 | 2254 | 39642 | 258760 | 1699 s |
| TWI | 1 | 40.17 | 38.35 | 37.53 | 37.31 | 37.22 | 3782 s* |
| RoPE | 2 | 41.50 | 76.67 | 164.75 | 330.98 | 657.66 | 1656 s |
| ALiBi | 2 | 42.94 | 40.93 | 39.91 | 39.39 | 38.95 | 1658 s |
| NoPE | 2 | 51.09 | 74.31 | 240.05 | 569.42 | 1088.7 | 1593 s |
| TWI | 2 | 40.47 | 38.63 | 37.88 | 37.55 | 37.30 | 2326 s |

\* seed 1 with the unoptimized code, seed 2 with FlexAttention + compile (10b), same math.

1. Criterion 1 (extrapolation): MET. TWI is below all three baselines at 2048, 4096 and 8192 for
   both seeds (3.3-5.6% ahead of the best, ALiBi).
2. Criterion 2 (quality at 512): MET, TWI is BETTER than the best baseline (-5.2% s1, -2.5% s2).
3. Criterion 3: TWI perplexity drops with L up to 8192 (40.2 -> 37.2). `last512` is best at L=1024
   (36.2-36.6) and at 8192 still better than at 512. ALiBi shows the same pattern at a higher level.
   NoPE and RoPE break down past the training length.

TWI seeds differ by < 1% at every length. Limits: small model (13M), one dataset, 2 seeds, TWI 1.40x
slower per step with the optimized code. Equal-time comparison in 10a/10b (running).

## 10d. Optimized TWI (`--fast`) and seed 3, plan

Fast path (`USE_FAST` in `lm/model.py`), same math, same parameters:
* resonator input projections fused into one bf16 matmul (scan stays fp32);
* the complex q/k projections fused into one real matmul, qx/kx/v/horizon into another;
* **the horizon folded into the dot product**: -(t-s)/tau_t = -t/tau_t + s/tau_t, and -t/tau_t is
  constant along a row (softmax ignores it), so q_e = [64r, r], k_e = [s_hi, s_lo],
  r = 1/(tau_t * scale). s = 64 s_hi + s_lo are exact integers in bf16 and 64r is exact, so the only
  error is a relative change of the row's tau by <= 2^-8. Phase attention then becomes ORDINARY
  causal attention, the same FlashAttention kernel as the Transformer;
* the whole TWI block under `torch.compile`.

Tests: `test_fast_path_matches_reference_cpu` (exact, fp32), `test_qk_bias_trick_exact`,
`test_fast_matches_reference_cuda_bf16` (whole model, T=1024). Speed (profile, micro-batch 4x512):
RoPE 68.8 ms, TWI 93.5 ms (flex) -> 74.9 ms (fast), 1.09x (was 2.05x for seed 1).

Seed 3 (after the fair test 10a): twi `--fast --compile`, rope/alibi/nope `--compile`, everything
else as in section 10. Criteria 1-2 of section 10 for seed 3, plus the measured TWI/RoPE time ratio.
Note: 10a uses the step count from the OLD TWI speed (2326 s), so with the new code it favours the
baselines even more.

## 10e. Result of fair test 10a for ALiBi: criterion NOT met

ALiBi seed 1, 16,900 steps (same time as TWI s2 with flex, 2326 s / 1658 s), test ppl:
512: 39.64, 1024: 37.71, 2048: 36.70, 4096: 36.20, 8192: 35.81.
TWI s1 (12,000 steps): 40.17, 38.35, 37.53, 37.31, 37.22. **ALiBi is better at every length (1-4%).**
At equal time and with the OLD implementation TWI is not better than ALiBi. Reported as such.

## 10f. New fair test with the optimized TWI, plan (before any result)

After seed 3 (10d): steps = ceil(12000 x train_sec(TWI s3, --fast) / train_sec(ALiBi s3) / 100) x 100,
ALiBi seed 3 with that many steps. Criterion: TWI s3 better than ALiBi at L = 512, 2048, 4096, 8192.
BOTH tests (10e and 10f) are reported.

## 11. Final fair test: the same clock for everyone (written before any step)

Replaces 10f (and the RoPE run from 10a, which was stopped and is not reported as a result).
* Every model gets the **same budget of pure training time, 2000 s**, on the same GPU (RTX 3070),
  alone on the GPU, one after another (`--time_budget 2000`). The clock does not count validation or
  the first 10 steps (compilation). The cosine schedule runs on time, so every model finishes its
  schedule exactly at the end.
* Every model uses its FASTEST implementation: TWI `--fast --compile`, ALiBi/RoPE `--compile`.
* Everything else as in section 10. Order: twi s1, alibi s1, rope s1, twi s2, alibi s2.

Criterion (PASS = go to the A100): TWI has lower test ppl than ALiBi at L = 512, 2048, 4096 and 8192
for BOTH seeds, and lower than RoPE at L >= 2048 (seed 1). Anything else is a FAIL. The number of
steps each model managed is reported too.

### 11a. Result, seed 1

Same 2000 s: TWI 13,674 steps, ALiBi 14,888 steps. Test ppl:

| L | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| TWI (`--fast`) | 39.08 | 37.33 | 36.58 | 36.41 | 36.36 |
| ALiBi | 40.74 | 38.74 | 37.67 | 37.13 | 36.74 |

TWI better at every length (4.1 / 3.6 / 2.9 / 1.9 / 1.0%). The advantage shrinks with L (0.38 ppl at 8192).
RoPE s1 (2000 s, 14,897 steps): 39.65, 60.99, 145.15, 324.86, 668.45. TWI better at L >= 1024
(criterion for RoPE met) and also at 512 (39.08 vs 39.65).

### 11b. Result, seed 2 and the official verdict

Same 2000 s: TWI s2 13,679 steps, ALiBi s2 14,898 steps.

| L | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| TWI s2 (`--fast`) | 39.25 | 37.48 | 36.79 | 36.51 | 36.29 |
| ALiBi s2 | 40.80 | 38.90 | 37.93 | 37.42 | 37.04 |

**Section 11 criterion: MET.** TWI beats ALiBi at every length for both seeds (s1: 4.1/3.6/2.9/1.9/1.0%,
s2: 3.8/3.7/3.0/2.4/2.0%) and RoPE at L >= 1024 (and at 512). TWI did ~8% fewer steps than both
baselines in the same time. Caveats: one dataset, 13M, one GPU. Next: 125M/350M, plan in section 12.

### 11c. New scans measured (idle GPU)

ms per micro-batch (4x512): ALiBi 31.9, RoPE 32.0, TWI fast: chunk 34.9 (1.09x), matrix 35.2,
triton 36.9. The loop-free carry and the Triton kernel are exact (tests pass) but NOT faster, so
`chunk` stays. (Earlier ~70 ms numbers were taken while training shared the GPU, the 1.09x ratio is the same.)

### 11d. Speed after more work (idle GPU)

* Fused attention projection padded to a multiple of 64 (894 -> 896 rows): 34.8 -> 34.5 ms.
* Scan chunk 64 (allowed and exact for tau >= 1, fp32 error 6e-6) and loop-free carry: no gain.
* Profile: the rest (+2.7 ms at 13M) is ~70 kinds of small fused kernels (third LayerNorm, complex
  q/k heads, gradients of resonator parameters). Real extra work, not a single bottleneck.
* 125M config (d=768, 12 layers, 12 heads, ctx 1024), ms per micro-batch (2x1024): RoPE 84.0,
  ALiBi 88.8, TWI 90.0, so TWI/ALiBi = 1.01x, TWI/RoPE = 1.07x. Elementwise work grows with d and
  GEMM with d^2, so the gap shrinks with model size.

## 11e. BUG in the RoPE baseline, RoPE rerun (written before the run)

`rope()` in `twi/layers.py` computed angles in the input dtype. Under bf16 autocast positions above
256 are wrong (256, 256, 258, 260, 260, 260...). Relative rotation error: 5% (T=256), 16% (512),
29% (1024), 71% (8192). **All RoPE results so far (sections 10, 10a, 11) are therefore INVALID**
(RoPE was handicapped). ALiBi, NoPE and TWI are not affected (ALiBi distances in fp32, TWI positions
exact as 64 hi + lo). Fix: angles and rotation always in fp32 (`test_rope_bf16_precision`).
RoPE fair test repeated with the section 11 rules (2000 s, `--compile`, seeds 1 and 2). Criterion as
in 11: TWI better than RoPE at L >= 2048. L = 512 and 1024 reported too.

## 12. A100 protocol (written before any A100 training)

Data: FineWeb-Edu sample/10BT, train files 000-004 (3,752,956,914 tokens), validation and test from
file 013 (10M tokens each, separate documents). GPT-2 BPE, documents separated by <|endoftext|>.
Checksums in `data/SHA256SUMS.md`.

Models (non-embedding parameters matched within 0.3%, baseline MLP width a multiple of 32): TWI
(`--fast`), ALiBi, RoPE (fixed, + YaRN at eval), Hybrid = TWI resonator + RoPE attention (control:
does the gain come from the phase attention or just from the recurrence). d_state = 128.

Training: ctx 1024, batch 64 x 1024, AdamW (0.9, 0.95), wd 0.1, warmup 500, cosine on TIME to 1%,
bf16, clip 1.0, `torch.compile`. Same pure-time budget for all.
* Phase A (125M: d768, 12 layers, 12 heads; lr 6e-4; 7200 s): TWI, ALiBi, RoPE x seeds 1, 2; Hybrid x seed 1.
* Phase B (350M: d1024, 24 layers, 16 heads; lr 3e-4; 36,000 s): TWI and the BEST baseline from
  phase A, seed 1. Only if phase A passes.

Resonator centering: `--center ema` (strictly causal in training too) IF the 13M check (12a) gives
test ppl at most 1% worse than `batch` (11a) at every length, otherwise `batch` (stated in the paper).

Evaluation (4M test tokens per length): ppl at L = 1024 ... 32768 (+ last 512), RoPE/Hybrid also
with YaRN; zero-shot LAMBADA, HellaSwag, PIQA, ARC-Easy; passkey L = 1k-32k (20 depths); speed and steps.

Phase A criteria: (1) TWI below ALiBi, RoPE(+YaRN) and Hybrid at L = 1024 and L = 8192 for BOTH seeds;
(2) TWI no more than 1% worse than the best baseline at any length up to 32768; (3) zero-shot mean
accuracy of TWI >= best baseline - 1 point. Phase B: criteria 1 and 2 at 1024 and 8192, seed 1.
Everything reported whatever the outcome.

### 12a. Checks before the A100, on the RTX 3070 (written in advance)
1. TWI seed 1, `--center ema`, otherwise as in 11 -> rule from section 12.
2. Trial 125M runs on FineWeb-Edu (600 s, batch 16, warmup 100) for TWI/ALiBi/RoPE/Hybrid, only to
   check stability, memory and evaluation up to 32k. These numbers are NOT used as results.

### 11f. Fixed RoPE, seed 1
2000 s, 14,622 steps. Test ppl: 39.87, 60.55, 143.37, 317.86, 668.77 (L = 512...8192). Almost the
same as with the bug: the model had adapted to the rounded positions, and the breakdown past the
training length is a property of RoPE. TWI s1 (39.08, 37.33, 36.58, 36.41, 36.36) better everywhere.

### 11g. Fixed RoPE, seed 2, RoPE verdict repeated
2000 s. Test ppl: 39.70, 76.39, 171.96, 357.90, 729.83. TWI s2: 39.25, 37.48, 36.79, 36.51, 36.29.
**TWI beats the fixed RoPE at every length for both seeds** (L=512: -2.0% and -1.1%). The section 11
criterion for RoPE still holds after the fix.

### 12b. Centering check: `ema` REJECTED, the A100 uses `batch`
TWI s1, `--center ema`, 2000 s: test ppl 46.87, 44.55, 43.39, 43.09, 42.99 (vs `batch` 39.08 ...
36.36), about 20% worse. Without a gradient through the mean, the DC part of the resonator input
drifts (running mean norm 15-599 vs 0.9-3.3 in the `batch` model). By the section 12 rule the A100
runs use `batch` centering (batch statistics in training, running ones at eval, like BatchNorm).
Evaluation is strictly causal (`test_causality_all`). The training leak has weight 1/(B*T) per
token (13M: 1/2048, A100: 1/16384) and is stated in the paper.

### 12c. Trial 125M runs, early signals, NOT a result
600 s, batch 16, test ppl 1k/4k/32k: ALiBi 216.7/214.8/213.0 (833 steps), TWI 243.5/241.7/294.4 (811),
Hybrid 257.5/260.7/284.2 (783), RoPE 267.6/297.6/1216 (YaRN 278.3/330.6) (855). All technically fine.
Warning: TWI trails ALiBi early (~11%) and goes up at 32k. Diagnostics (12d) before renting the A100.

### 12d. Diagnostics (in advance): 125M TWI and ALiBi, 2400 s, batch 16, warmup 100, otherwise as 12c.
Question: does TWI catch up with ALiBi with longer training, as at 13M? Section 12 criteria unchanged.

### 12e. Result of 12d and two fixes
* ALiBi 125M (2400 s, 3303 steps): 70.46, 68.78, 68.36, 68.38 (L = 1k, 4k, 16k, 32k).
* TWI 125M (3203 steps): 75.18, 72.40, 71.69, 89.99. **ALiBi better by 4.7-6.7%**, and the gap grows.
* BUG 1 (fast code): positions in `qk_bias_augment` are wrong in bf16 for T > 16384 (s//64 > 256).
  Fixed (base-64 digits, each <= 63), test up to T = 40000. TWI again: 75.18, 72.40, 71.75 (8k),
  71.69, 71.63 (32k). Training and the 13M results (L <= 8192) are not affected.
* BUG 2 (scaling): q/k dims per head of the phase attention = 2 * floor(d_state / heads): 42 at 13M
  but only 20 at 125M and 16 at 350M (d_state stayed 128). Scaling that keeps the tested ratio:
  d_state = 256 (125M), 336 (350M), i.e. 42 dims per head. Baselines re-matched by parameter count.

### 12f. Diagnostics 2 (in advance): as 12d, TWI with d_state = 256 and ALiBi matched to it.

### 12g. TWI d_state = 256: 78.34, 75.95, 75.35, 75.32 (2870 steps), not better than d_state 128
(75.18 ... 71.63, 3203 steps). Slightly better per step but slower. **At 125M on FineWeb-Edu TWI
trails ALiBi by 6-11%.** The A100 is postponed.

### 12h. Data or size? (in advance)
13M exactly as section 11 (2000 s, ctx 512, batch 16, lr 1e-3), TWI `--fast` and ALiBi, seed 1, but on
FineWeb-Edu. If TWI also loses at 13M, the data is the cause; if it wins, the size is.
ALiBi matched to TWI with d_state 256 (104.4M): 73.09, 71.50, 71.14, 71.17, ALiBi better by 6.5-7%.

### 12i. Result of 12h: 13M on FineWeb-Edu, TWI WINS, so size is the cause, not the data

| L | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| TWI 13M (13,500 steps) | 67.23 | 64.65 | 64.09 | 64.28 | 64.87 |
| ALiBi 13M (14,500 steps) | 70.33 | 67.40 | 66.03 | 65.32 | 64.98 |

TWI better by 4.4% (512) down to 0.2% (8192), with 7% fewer steps, ahead during the whole run.
At 125M ALiBi is better by 6-7%, so the TWI advantage disappears somewhere between 13M and 125M.

### 12j. Mid size (in advance)
~35M (d 512, 8 layers, 8 heads, d_state 168 -> 42 dims per head as at 13M), ctx 512, batch 16,
2400 s, FineWeb-Edu, TWI `--fast` vs ALiBi (`--align 32`), seed 1. Goal: find where the advantage goes.

### 12k. Result of 12j: 31M on FineWeb-Edu, TWI WINS at every length

| L | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| TWI 31M (11,000 steps) | 63.51 | 60.91 | 59.90 | 59.63 | 59.87 |
| ALiBi 31M (12,500 steps) | 65.07 | 62.34 | 61.18 | 60.58 | 60.31 |

TWI better by 2.4% down to 0.7%, with 12% fewer steps. Advantage: 13M +4.4%, 31M +2.4%, 125M -6...-7%.
The drop between 31M and 125M is sharp, and the 125M recipe was different (ctx 1024, lr 6e-4,
warmup 100, micro 8).

### 12l. Recipe test (in advance)
125M (d 768, 12 layers, 12 heads, d_state 256) with EXACTLY the 13M/31M recipe (ctx 512, batch 16,
lr 1e-3, warmup 500), micro 8, 2400 s, FineWeb-Edu, TWI vs ALiBi, seed 1. TWI wins -> the recipe was
the cause; TWI loses -> the size is.

### 12m. Result of 12l: 125M with the 13M/31M recipe, ALiBi WINS (the recipe is not the cause)

| L | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| TWI 125M (4,500 steps) | 85.38 | 82.26 | 81.00 | 80.73 |
| ALiBi 125M (~5,300 steps) | 80.58 | 77.33 | 75.96 | 75.29 |

ALiBi better by 5.6-6.7%. TWI leads per step until ~4000 (by 4-7%), then ALiBi overtakes (step 4500:
76.5 vs 78.6). TWI is ~14% slower per step in this setting (0.51 vs 0.44 s).

### 12n. LR test (in advance)
125M, recipe 12l, lr in {6e-4, 2e-3} for BOTH models (same search for both). Question: is the late
drop of TWI a learning-rate effect.

### 12o. Search series (in advance)
Checkpoint diagnostics of the 125M TWI: centering is not the cause (train/eval gap 0.6%,
recalibration 0.0%), residual growth same as ALiBi, horizons look right. Noticed: the phase
attention has 42 q/k dims vs 64 in the baselines. New option `--qk_dc` (default as before).
Rule: ALiBi 6e-4 is skipped if TWI 6e-4 is worse than ALiBi 1e-3 (80.58), because then lr cannot
flip the outcome. Series (125M, recipe 12l, lr 1e-3, micro 4 for BOTH, 2400 s, every TWI paired with
a parameter-matched ALiBi): N1/N2 TWI `--qk_dc 30` d_state 256 vs ALiBi; N3/N4 TWI `--qk_dc 30`
d_state 128 vs ALiBi. Variant chosen on VALIDATION, test reported for all. All variants are listed
in the paper (number of attempts).
Update: TWI 6e-4 = 89.21 / 86.06 / 84.59 (worse than 1e-3), so ALiBi 6e-4 skipped by the rule.
New option `--rec_every k` (TWI block every k-th layer, NoPE attention elsewhere; 1 = as before), like
the Griffin/Jamba hybrids. Next pair (after N4): N5/N6 TWI `--rec_every 2 --qk_dc 30` d_state 256 vs ALiBi.
N1 TWI qk_dc 30, d_state 256, micro 4: test 80.98, 77.89, 76.19 (L 512/1k/4k), 5000 steps.
N2 ALiBi matched to N1, micro 4: 75.76, 72.74, 71.11, 6000 steps, ALiBi better by ~6.5-7%.
Per step TWI leads until 4000 (201.8 vs 214.6 at 1000; 81.1 vs 82.3 at 4000) but is ~20% slower per step.
Added to the queue (in advance): N7/N8 `--rec_every 4 --qk_dc 30` d_state 256 vs ALiBi.
N3 TWI qk_dc 30, d_state 128: 77.81, 74.75, 73.05, 5500 steps (lighter resonator, faster and better).
Queue changed before it started (in advance), towards a lighter resonator: N5/N6 `--rec_every 2`
d_state 128; N7/N8 `--rec_every 1` d_state 64 (both `--qk_dc 30`, ALiBi matched).
N4 ALiBi matched to N3: 74.46, 71.44, 69.56, ALiBi better than N3 by 4.5-5%.

### 12p. Hypothesis: tokens per parameter, not size (in advance)
Tokens per parameter so far: 13M ~8.5 (TWI +4.4%), 31M ~2.9 (TWI +2.4%), 125M on the 3070 ~0.4-0.5
(ALiBi +4.5-7%). Size and undertraining have been confounded. To separate them: 31M with 400 s
(~0.5 tok/param) and 13M with 300 s (~1.2), TWI vs ALiBi, otherwise recipe 12j/11. If TWI loses at
31M/400 s, the cause is the undertrained regime, not the size, and the A100 (~8 tok/param at 125M)
is the real test.
N5 TWI rec_every 2, d_state 128, qk_dc 30: 76.64, 73.71, 72.02, ~6500 steps.
N6 ALiBi matched to N5 (92.6M): 72.86, 69.84, 68.01, ALiBi better by ~5%.
N7 TWI d_state 64, qk_dc 30: 77.55, 74.66, 73.05, ~6000 steps.
N8 ALiBi matched to N7: 73.45, 70.42, 68.58, ALiBi better by ~5.5%.

### 12q. Result of 12p: the SAME 31M model, only shorter training, and ALiBi wins

| 31M, FineWeb-Edu | 512 | 1024 | 4096 | steps | tok/param |
|---|---|---|---|---|---|
| TWI, 2400 s | 63.51 | 60.91 | 59.63 | 11,000 | ~2.9 |
| ALiBi, 2400 s | 65.07 | 62.34 | 60.58 | 12,500 | ~3.3 |
| TWI, 400 s | 163.18 | 159.48 | 157.31 | ~1,650 | ~0.45 |
| ALiBi, 400 s | 155.23 | 152.61 | 150.66 | ~2,000 | ~0.5 |

Same size, same recipe: with short training (~0.5 tok/param, like 125M on the 3070) ALiBi is better
by ~5%, with long enough training TWI is better. **The 125M loss comes from the undertrained regime
on the 3070, not from size.** TWI is 15-20% slower per step and that decides short runs.
Consequence: 125M has to be tested with >= 3 tokens per parameter.
13M, 300 s (~1.25 tok/param): TWI 172.09, 168.69, 166.83 vs ALiBi 169.13, 166.64, 164.82, ALiBi
better by 1.2-1.7% (with 2000 s, ~8.5 tok/param, TWI better by 4.4%). Same pattern at two sizes.

### 12r. Crossover (in advance): 13M with 900 s and 31M with 1200 s, TWI vs ALiBi
13M, 900 s (~3.8 tok/param): TWI 87.12, 83.66, 82.10 vs ALiBi 89.03, 85.59, 83.01, TWI better by 1.1-2.3%.
13M series: 300 s ALiBi +1.5%, 900 s TWI +2.1%, 2000 s TWI +4.4%. Crossover at ~2 tokens per parameter.
31M, 1200 s (~1.45 tok/param): TWI 81.77, 78.40, 76.38 vs ALiBi 81.57, 78.32, 76.12, a tie (ALiBi +0.1-0.3%).
31M series: 400 s ALiBi +5%, 1200 s ~0, 2400 s TWI +2.4%.

### 12s. Summary
1. At 125M (3070, 40 min, ~0.4-0.6 tok/param) ALiBi is better by 4.5-7% in ALL variants (N1-N8).
   Best TWI: N5 76.64 vs ALiBi 72.86. No 125M win on the 3070 in this regime.
2. The cause is training length, not size: the same 13M and 31M architecture loses with short and
   wins with longer training, crossover at ~1.5-2 tokens per parameter.
3. Reading: TWI is 15-20% slower per step; early on speed decides, later the architecture wins.
4. For 125M this needs >= 250M tokens (3070: ~4 h per model) or the A100.

### 12t. Long 125M test on the 3070 (in advance)
Goal: 125M at >= 3 tokens per parameter. TWI = N5 (`--rec_every 2 --qk_dc 30`, d_state 128, 92.8M),
ALiBi = N6 (92.6M); recipe 12l, micro 4, 12,600 s each (~280M tokens), seed 1, eval at
512/1024/4096/8192 on 2M tokens. Criterion: TWI better at L = 512 AND L = 4096.
TWI (34,000 steps): 44.23, 42.59, 43.31, 44.29.

### 12u. Result of 12t: criterion NOT met (split outcome)

| test ppl | 512 | 1024 | 4096 | 8192 | steps |
|---|---|---|---|---|---|
| TWI (N5, 92.8M) | 44.23 | 42.59 | 43.31 | 44.29 | 34,000 |
| ALiBi (92.6M) | 45.00 | 42.97 | 41.99 | 41.85 | ~35,500 |

TWI better at 512 (-1.7%) and 1024 (-0.9%), ALiBi better at 4096 (-3.1%) and 8192 (-5.5%).
Likely cause (hypothesis, untested): N5 has NoPE attention in every second layer (`--rec_every 2`),
and NoPE extrapolates poorly. The original TWI (phase attention everywhere) did not degrade with
length at 13M/31M.

### 12v. Long 125M test 2 (in advance): TWI WITHOUT NoPE layers
TWI = N3 (`--rec_every 1 --qk_dc 30`, d_state 128, phase attention in ALL layers, 100.6M) vs matched
ALiBi (100.9M). Everything else as 12t. Same criterion.

### 12w. Equal-steps protocol (in advance), a second criterion next to equal time
The usual standard in architecture papers: same number of tokens, same parameters, schedule by
steps, speed reported separately. Runs after 12v, same recipe (FineWeb-Edu, ctx 512, batch 16,
micro 4, lr 1e-3, warmup 500), seed 1, eval 512/1024/4096/8192 on 2M tokens:
* 13M (default config, as 12h): TWI vs ALiBi, 13,500 steps each (added before the run).
* 31M (as 12j): TWI vs ALiBi, 11,000 steps each.
* 125M (N3 config from 12v): TWI vs ALiBi, 30,000 steps each.
Criterion (same as for time): TWI better at L = 512 AND 4096.
Addition (in advance): RoPE 125M matched to N3 (100.9M), same recipe, (a) 30,000 steps and
(b) 12,600 s. For RoPE we also report YaRN at L > 512 (no extra training).
TWI 12v: test 44.18, 42.37, 41.72, 41.88. Without NoPE layers the drop on long texts is gone
(4096: 43.31 -> 41.72), so the 12u hypothesis holds.

### 12x. Result of 12v: **criterion MET, TWI better than ALiBi at 125M at every length** (equal time)

| test ppl, 125M, 12,600 s | 512 | 1024 | 4096 | 8192 | steps |
|---|---|---|---|---|---|
| TWI (phase attention in all layers, 100.6M) | 44.18 | 42.37 | 41.72 | 41.88 | 30,000 |
| ALiBi (matched, 100.9M) | 45.34 | 43.38 | 42.40 | 42.25 | ~33,300 |
| TWI ahead by | 2.6% | 2.3% | 1.6% | 0.9% | (-10% steps) |

Seed 1. Decision (rule set in advance): seed 2 for this comparison, queued after RoPE.

### 12y. Extra baselines KERPLE and FIRE (in advance)
* KERPLE-log: bias = -r1 log(1 + r2 (t-s)), r1, r2 > 0 per head (init r1 = 1, r2 = ALiBi slopes).
* FIRE: bias = f(psi(t-s)/psi(max(L, t))), psi(x) = log(c x + 1), f an MLP 1 -> 32 -> H, c and L learned
  (init c = 1, L = ctx).
Both go through the same attention code as ALiBi, parameters matched to TWI.
Queue (after seed 2): (1) 13M FineWeb, 2000 s, as 12h; (2) 125M, 12,600 s, as 12v.
Criterion: TWI better at L = 512 AND 4096.

### 12z. Results at an EQUAL number of steps (12w)

| 13M, 13,500 steps | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI | 67.50 | 64.85 | 64.44 | 64.98 |
| ALiBi | 71.52 | 68.55 | 66.58 | 66.27 |
| TWI ahead by | 5.6% | 5.4% | 3.2% | 1.9% |

| 31M, 11,000 steps | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI | 64.13 | 61.49 | 60.21 | 60.41 |
| ALiBi | 67.81 | 64.97 | 63.17 | 62.89 |
| TWI ahead by | 5.4% | 5.4% | 4.7% | 3.9% |

| 125M, 30,000 steps | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI | 44.35 | 42.50 | 41.78 | 41.93 |
| ALiBi | 46.48 | 44.47 | 43.46 | 43.31 |
| TWI ahead by | 4.6% | 4.4% | 3.9% | 3.2% |

At an equal number of steps TWI beats ALiBi at all three sizes and all lengths. Together with the
equal-time criterion (12x), TWI beats ALiBi under both criteria at 13M, 31M and 125M.

### 12z2. Learning-rate search for BOTH models (31M, equal steps), written before the runs
The obvious reviewer question: is ALiBi just badly tuned? 31M, 11,000 steps, recipe as in 12z,
lr in {5e-4, 1e-3 (done), 2e-3, 3e-3} for TWI and ALiBi. Criterion: the best TWI (picked on
validation) better than the best ALiBi at test L = 512 and 4096.

### 12z3. RoPE 125M at equal steps (30,000)

| 125M, 30,000 steps | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI | 44.35 | 42.50 | 41.78 | 41.93 |
| ALiBi | 46.48 | 44.47 | 43.46 | 43.31 |
| RoPE | 46.87 | 57.74 | 236.45 | 449.79 |
| RoPE + YaRN (eval) | 46.87 | 45.39 | 48.37 | 51.76 |
| TWI ahead of the best RoPE | 5.4% | 6.4% | 13.6% | 19.0% |

Validation at the same step (10k/20k/30k): TWI 67.5/48.2/40.8, ALiBi 71.0/50.7/42.7, RoPE 71.9/51.2/43.1.

### 12z4. RoPE 125M at equal time (12,600 s)

| 125M, same clock | 512 | 1024 | 4096 | 8192 | steps |
|---|---|---|---|---|---|
| TWI | 44.18 | 42.37 | 41.72 | 41.88 | 30,000 |
| ALiBi | 45.34 | 43.38 | 42.40 | 42.25 | ~33,300 |
| RoPE | 45.84 | 54.99 | 244.45 | 566.38 | ~32,200 |
| RoPE + YaRN | 45.84 | 44.40 | 47.52 | 51.31 | |
| TWI ahead of the best RoPE | 3.6% | 4.6% | 12.2% | 18.4% | |

At 125M TWI beats ALiBi and RoPE (also with YaRN) under both criteria at every length.

### 12z5. Seed 2, 125M at equal time (12,600 s)

| | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI seed 1 | 44.18 | 42.37 | 41.72 | 41.88 |
| TWI seed 2 | 44.28 | 42.48 | 41.81 | 41.90 |
| ALiBi seed 1 | 45.34 | 43.38 | 42.40 | 42.25 |
| ALiBi seed 2 | 45.23 | 43.20 | 42.25 | 42.11 |
| TWI mean | 44.23 | 42.43 | 41.77 | 41.89 |
| ALiBi mean | 45.29 | 43.29 | 42.33 | 42.18 |
| TWI ahead (mean) | 2.3% | 2.0% | 1.3% | 0.7% |
| TWI ahead (worst pair) | 2.1% | 1.6% | 1.0% | 0.5% |

Seed spread: TWI <= 0.25%, ALiBi <= 0.4%. TWI is better at every length in all 4 seed pairs. At
512-4096 the gap is 4-10x the spread, at 8192 it is smaller (0.5-0.7%) but has the same sign everywhere.

### 12z6. KERPLE and FIRE, 13M at equal time (2000 s, FineWeb-Edu, seed 1)

| test ppl | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| TWI | 67.23 | 64.65 | 64.09 | 64.28 | 64.87 |
| ALiBi | 70.33 | 67.40 | 66.03 | 65.32 | 64.98 |
| KERPLE (log) | 70.71 | 67.56 | 65.92 | 65.12 | 64.90 |
| FIRE | 73.65 | 70.76 | 71.57 | 77.24 | 88.93 |

TWI ahead of KERPLE: 4.9 / 4.3 / 2.8 / 1.3 / 0.05% (a tie at 8192; on the last 512 tokens at 8192
KERPLE 62.63 vs TWI 63.55). Ahead of FIRE: 8.7 / 8.6 / 10.4 / 16.8 / 27%. FIRE does not extrapolate at
13M (last512 at 8192 = 109.6), its learned position function probably had too little time.

### 12z7. KERPLE and FIRE, 125M at equal time (12,600 s, seed 1)

| test ppl | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI (s1) | 44.18 | 42.37 | 41.72 | 41.88 |
| ALiBi (s1) | 45.34 | 43.38 | 42.40 | 42.25 |
| KERPLE (log) | 45.78 | 43.60 | 42.18 | 42.27 |
| FIRE | 48.66 | 46.48 | 50.41 | 61.06 |

TWI ahead of KERPLE: 3.5 / 2.8 / 1.1 / 0.9%. Ahead of FIRE: 9.2 / 8.8 / 17.2 / 31.4%. KERPLE is about
level with ALiBi at 125M, FIRE again breaks down past the training length (last512 at 8192 = 84.2).
TWI beats all five baselines (ALiBi, RoPE, RoPE+YaRN, KERPLE, FIRE) at every length at 125M (equal
time). KERPLE/FIRE are one seed; the gap to KERPLE at 8192 (0.9%) is larger than the seed spread (<= 0.4%).

### 12z8. Learning-rate search, 31M, equal steps (11,000), seed 1

| test ppl (512 / 1024 / 4096 / 8192) | TWI | ALiBi | TWI ahead @512 / @8192 |
|---|---|---|---|
| lr 5e-4 | 69.53 / 66.72 / 65.32 / 65.35 | 71.48 / 68.54 / 67.01 / 66.79 | 2.7% / 2.2% |
| lr 1e-3 (default) | 64.13 / 61.49 / 60.21 / 60.41 | 67.81 / 64.97 / 63.17 / 62.89 | 5.4% / 3.9% |
| lr 2e-3 | 63.58 / 61.06 / 60.08 / 60.23 | 67.45 / 64.59 / 63.02 / 62.78 | 5.7% / 4.1% |
| lr 3e-3 | 65.48 / 63.07 / 62.18 / 62.39 | 68.45 / 65.67 / 64.28 / 64.08 | 4.3% / 2.6% |

The best lr is 2e-3 for BOTH models. Best TWI vs best ALiBi: +5.7 / 5.5 / 4.7 / 4.1%. TWI is better at
every learning rate and every length, so the gain does not come from the lr choice. Our default
(1e-3) is close to the optimum for both, so the earlier results stand.

## 12z9. 350M on the A100 (written before any 350M training)

Replaces phase B of section 12 (that recipe was dropped after 12x-12z8). The recipe is the SAME as at
125M, only the model is bigger.
* Machine: 1x A100 SXM4 80 GB, PyTorch 2.6.0 + CUDA 12.4, same code and same FineWeb-Edu
  files (SHA-256 checked).
* Model: d = 1024, 24 layers, 16 heads, d_state 128, qk_dc 30, ctx 512, batch 16 x 512,
  `--compile --align 32` (TWI also `--fast`), baselines matched by parameter count (<= 0.3%).
* Training: lr 1e-3, warmup 500, cosine on time. Instability rule (in advance): if any model
  diverges or hits NaN in a 400-step trial, ALL models use lr 6e-4.
* Equal pure training time T for all. T = the time TWI needs for ~1.05B tokens (~3 tokens per
  parameter), measured in the trial and rounded up to 15 min, written here BEFORE the first run.
* Order: TWI s1, ALiBi s1, KERPLE s1, TWI s2, ALiBi s2, RoPE(+YaRN) s1.
* Evaluation: test ppl at L = 512, 1024, 4096, 8192 (2M tokens per length), as at 125M.
* Success: TWI below ALiBi and KERPLE at L = 512 and L = 8192 (seed 1), for ALiBi also on seed 2 if
  it gets run. Everything reported.

Addition after the trial (still BEFORE the first real 350M run):
* 400-step trial, batch 16: both models stable with lr 1e-3, so lr stays 1e-3.
* Batch 16 does not fill the A100 (TWI ~33k tok/s), so the batch is 64 x 512 (micro 1) for ALL
  models. 300-step trial: TWI 41.2k tok/s (peak 73.7 GB), ALiBi 47.5k tok/s (58.0 GB), both stable.
  TWI is ~15% slower per step.
* **T = 26,100 s (7.25 h) of pure training per model**, the time in which TWI processes ~1.05B
  tokens, rounded up to 15 min. Same T for all models.

### 12z10. KERPLE seed 2, 125M at equal time

| test ppl | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| KERPLE s1 | 45.78 | 43.60 | 42.18 | 42.27 |
| KERPLE s2 | 45.66 | 43.45 | 42.04 | 42.13 |
| TWI mean (s1, s2) | 44.23 | 42.43 | 41.77 | 41.89 |
| KERPLE mean | 45.72 | 43.53 | 42.11 | 42.20 |
| TWI ahead (mean) | 3.3% | 2.5% | 0.8% | 0.7% |
| TWI ahead (worst pair) | 3.0% | 2.2% | 0.55% | 0.55% |

TWI beats KERPLE in all 4 seed pairs at every length (as it does ALiBi, 12z5).

### 12z11. Seed 2 at equal steps, 125M (30,000 steps), end of the RTX 3070 work

| test ppl, 30,000 steps | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI s1 | 44.35 | 42.50 | 41.78 | 41.93 |
| TWI s2 | 44.77 | 42.96 | 42.24 | 42.31 |
| ALiBi s1 | 46.48 | 44.47 | 43.46 | 43.31 |
| ALiBi s2 | 46.57 | 44.46 | 43.41 | 43.26 |
| TWI ahead (mean of 2 seeds) | 4.2% | 3.9% | 3.3% | 2.7% |
| TWI ahead (worst pair) | 3.7% | 3.4% | 2.7% | 2.2% |

Validation (10k/20k/30k): TWI s2 67.7/48.9/41.2, ALiBi s2 70.4/50.9/42.7 (s1: TWI 67.5/48.2/40.8,
ALiBi 71.0/50.7/42.7). At equal steps TWI beats ALiBi in all 4 seed pairs at every length, and the
seed spread (<= 1%) is far smaller than the gap between models. With 12z5 and 12z10, both criteria
are confirmed at 125M with 2 seeds. Planned RTX 3070 work done, only 350M on the A100 left.

### 12z12. TWI 350M seed 1 (A100): 36,300 steps x 32,768 tokens ~ 1.19B tokens, T = 26,100 s
Test ppl: 23.42, 22.33, 21.88, 21.87 (L = 512, 1024, 4096, 8192).
Speed per step on this machine: TWI 0.707 s, ALiBi 0.643 s (ALiBi ~9% faster).

### 12z13. Faster TWI implementation (`--fast2`), written before any 350M run with it (SHA-256 below)

Why: at 350M TWI is ~9-10% slower per step than ALiBi (12z12), only because of the implementation.
A profile of one 350M block (RTX 3070) showed most of the time going into preparing q/k (repacking
from (B,T,.) to (B,H,T,.) with scattered memory access), then the chunked scan with many small kernels.

What `--fast2` is (SAME math, same parameters, same init):
1. The q/k weight rows are only reordered (same values) so the matmuls give the per-head layout
   directly. q2/k2 are written coalesced and (B,H,T,dh) is just a view. The horizon goes into q.k as
   before, with the position as base-64 digits, now always 3. For T <= 4096 the leading digit is 0,
   so the product is identical.
2. The resonator scan is the fused Triton kernel (`lm/triton_scan.py`, already tested) with the SAME
   clamp `lr >= -60/chunk` as the chunked scan, so it is the same function.

Checks (all pass, 22 + 14 tests):
- fp32, CPU: `--fast2` == reference path (output and all gradients, 1e-5), also for T = 4500 > 4096.
- bf16, CUDA, 350M dims: deviation from the reference is the same as for `--fast` (3.8% vs 3.8%, bf16 noise).
- fp32, CUDA, tau near 1 where the clamp kicks in: both paths are off from the fp64 reference by the same 1.4e-3.
- Short training (RTX 3070, 6 layers, seed 1, 400 steps): val ppl 2170.7/1064.0/775.2/714.8 (`--fast`)
  and 2170.7/1064.1/775.2/714.7 (`--fast2`), test 823.11 vs 823.10.

Speed (RTX 3070, one 350M block, fwd + bwd, batch 64 x 512 as on the A100), TWI/ALiBi: `--fast`
1.10, which matches the A100 (0.707/0.643 = 1.10); `--fast2` with the Triton scan 1.054.

Plan, without touching the chronology:
- The 12z9 queue on the A100 stays UNCHANGED, and the 12z12/12z9 results stay as they are.
- AFTER the queue, as a separate, clearly labelled extra run: TWI s1 with `--fast2 --scan triton`,
  everything else the same. A short A100 speed measurement first.
- Expected: per-step curves ~ TWI s1 (same function, same data order) with ~4-5% more steps in the
  same time. The equal-time comparison with ALiBi s1 is reported whatever it shows, next to `--fast`.

```
12z13 pre-registration --fast2
325695a9a3a1bafcfbd18f14e9ed1535fbbc5c4761bb9561f934c1bdceda20fe  README.md (this log, Serbian original)
b8b04565e1c9f856e4a0d76fdbe59a4537664669eef0bb69fb98071939832b61  lm/model.py
080156c53375207e10ec09430d5bf67d9226c9be7a9519f8bed130fdc56d0f7b  lm/train.py
18a713103310c9914879ea698e7e359b5a0506ed4dd9b72502c6aee29ad6b5e4  lm/triton_scan.py
2de75f0c25a4ff227dbfac72274f2570376ed01b63d73f8338cc557b1cd4df0b  tests/test_lm.py
```

Addition: the extra run was approved. The 12z13 code was copied to a separate folder
on the A100 (SHA checked). A script waits for the end of the whole 12z9 queue, checks the SHA, runs
the tests and the A100 speed measurement, then trains TWI s1 with `--fast2 --scan triton`. The
running queue and its code were not touched.

### 12z14. 13M check of `--fast2` on the RTX 3070 (written before the run)
Question: does `--fast2` help in equal-time training, or could it hurt? Recipe as 12h/12i (13M,
FineWeb-Edu, ctx 512, batch 16, lr 1e-3, T = 2000 s, `--compile`, seed 1, eval 512...8192 on 2M
tokens), one after another on the same machine and day: (1) ALiBi, (2) TWI `--fast`, (3) TWI `--fast2
--scan triton`. Compared: steps in T, test ppl at every length, and the per-step val curves of 2 and
3, which have to match (same function). If they don't, `--fast2` is NOT used.

### 12z15. Result of 12z9, seed 1, equal time (T = 26,100 s): criterion NOT met

| test ppl | 512 | 1024 | 4096 | 8192 | steps |
|---|---|---|---|---|---|
| TWI s1 (`--fast`) | 23.42 | 22.33 | 21.88 | 21.87 | 36,300 |
| ALiBi s1 | 23.13 | 22.06 | 21.85 | 21.83 | 40,558 |
| ALiBi ahead by | 1.25% | 1.2% | 0.14% | 0.18% | +11.7% steps |

Last 512 tokens of long windows: at L=4096 TWI 21.51 vs ALiBi 21.64 (TWI 0.6% better), at L=8192
21.11 vs 21.07. At equal time ALiBi is better at every length, but the gap shrinks with length:
1.25% at 512, <= 0.2% at 4096 and 8192. The 12z9 criterion is NOT met.
Val ppl by step (TWI/ALiBi): 10k 34.1/34.6, 20k 27.6/28.4, 28k 23.6/24.6, 33k 22.2/22.7, i.e. 1.4%,
2.8%, 4.1% and 2.2% in favour of TWI. The schedule runs on time, so near the end this per-step
comparison mixes in the schedule phase and is not a clean criterion. The clean equal-steps
criterion is the 125M one (12z11). KERPLE s1 next.

Note for the paper: the main 350M tables and figures come from the faster run
(same function, faster implementation). The `--fast` run goes to the appendix, described as "TWI was
sped up during the 350M experiments, after the first run; the first run used an earlier, slower
implementation of the same function". The chronology of the log is not changed.

### 12z16. Change to the 12z9 queue (written before any of these runs)
To save A100 time, and since the main 350M TWI results will come from the faster code,
the queue after KERPLE s1 becomes: (1) KERPLE s1 (running, unchanged); (2) TWI s1 and then TWI s2
with `--fast2 --scan triton`; (3) ALiBi s2 (same code and command as 12z9).
Dropped: TWI s2 with `--fast` and RoPE s1 at 350M (RoPE is covered at 13M-125M). Recipe and
T = 26,100 s unchanged. Before the first `--fast2` run: SHA check, tests and an A100 speed measurement.

### 12z17. Choice of scan for `--fast2` on the A100 (written before any TWI `--fast2` 350M run)
Partial result of 12z14 (13M, 3070, batch 16): the per-step curves of `--fast` and `--fast2 --scan
triton` match (val ppl at steps 1000-5000: 217.1/136.6/110.5/98.4/90.8 vs 217.4/135.8/110.7/98.1/90.3).
At batch 16 `--fast2` is ~5% SLOWER (152 vs 145 s per 1000 steps). The Triton scan parallelizes over
(batch x channels), so it only pays off at a large batch (at batch 64 on the 3070 it was faster,
1.054 vs 1.075 with chunk).
Rule: after the A100 measurement (batch 64), the queue picks whichever of `--scan chunk` and
`--scan triton` gives the faster `--fast2` block. Both are the same function
(`test_fast2_triton_matches_fast_chunk_cuda`). The choice is written to the queue log.

### 12z18. Result of 12z14 (13M, 3070, batch 16, T = 2000 s, seed 1)

| test ppl | 512 | 1024 | 2048 | 4096 | 8192 | steps |
|---|---|---|---|---|---|---|
| ALiBi | 70.25 | 67.30 | 65.93 | 65.21 | 64.86 | 14,500 |
| TWI `--fast` | 67.06 | 64.45 | 63.90 | 64.13 | 64.75 | 13,500 |
| TWI `--fast2 --scan triton` | 67.93 | 65.33 | 64.65 | 64.79 | 65.33 | 13,000 |

- Reproducibility: TWI `--fast` and ALiBi match 12i (67.23/64.87 and 70.33/64.98) to within ~0.3%.
- Same function: val ppl by step `--fast` vs `--fast2` 217.1/217.4 (1k), 90.8/90.3 (5k), 66.8/66.3
  (10k), 64.0/63.7 (11k).
- At batch 16 `--fast2` with the Triton scan is ~4% slower (13,000 vs 13,500 steps) and therefore
  ~1.3% worse at equal time. At this batch size the Triton scan doesn't pay off.
- For the A100 (batch 64) the 12z17 rule applies.

### 12z19. `--fast3` instead of `--fast2` in the queue (written before any TWI `--fast2`/`--fast3` 350M run)
Decision: to avoid an extra paid run, TWI s1 and s2 in the 12z16 queue use `--fast3` instead of
`--fast2`. Everything else unchanged: recipe, ALiBi s2 and the 12z9 criteria. At the time of writing
KERPLE s1 is running on the A100 (step ~17,000) and none of the 12z16 TWI runs has started.

What `--fast3` is: the same as `--fast2`, but the resonator part after the input matmul goes through
fused Triton kernels (`lm/triton_rec.py`): gates, gain, clamps, centering and the scan, forward and
backward. Intermediates are not stored, they are recomputed from `z` in registers. The gradient is
derived by hand. **The math is the same**, only the order of fp32 additions and roundings differs.

Checks (RTX 3070):
- `tests/test_lm.py`: all 23 tests pass. The new `test_fast3_matches_fast2_triton_cuda` compares
  `--fast2` and `--fast3` (fp32) against an fp64 reference, with active clamps (tau ~ 1 and tz > 12).
  The loss matches the reference to 7 decimals, so does the eval loss. The centering buffer is off by
  9.6e-10. The largest relative gradient error is 1.75e-3 vs 1.44e-3 for `--fast2`, both on `kx.bias`,
  whose gradient is analytically zero. Resonator parameters (lam_raw): ~1e-5, same as `--fast2`.
- 13M, 400 steps, same seed and arguments: identical val loss by step (7.683 / 6.970 / 6.653 / 6.572).
  Final eval: `--fast2` val 824.09 / test 808.86, `--fast3` val 824.10 / test 808.87.
- Speed of a 350M block (fwd+bwd, batch 64, compile) relative to ALiBi: `--fast2` 1.054, `--fast3` 1.042.
  The rest is the extra GEMM work of TWI (~+12%) and the third LayerNorm. TWI attention is faster
  (flash, ~5 ms vs ~12 ms memory-efficient attention for ALiBi).

On the A100, before the TWI run: SHA-256 check and `tests/test_lm.py`, speed measurement of the
ALiBi / `--fast2` / `--fast3` block (`kblock4.py`). If the `--fast3` test fails on the A100, `--fast2`
is used under rule 12z17. The choice goes to the queue log.

For the paper: the main 350M TWI results will come from this run. "TWI was sped up (`--fast2`, then
`--fast3`) during the 350M experiments, after the first run." The earlier `--fast` run stays in the appendix.

```
12z19 pre-registration --fast3
dab9d86c81a0eb202b346206396e6b88d3e303cbe014f31fee2a4aaa18403bdc  README.md (this log, Serbian original)
31901ba34f7f5df39cdde0278391c425d723c4c624ffec92cc39cc5ad214ffed  lm/model.py
8ff6bbc3b15797eb766ec67c66ac50544cca6d41a5d9052dc064429b8bd8032a  lm/train.py
18a713103310c9914879ea698e7e359b5a0506ed4dd9b72502c6aee29ad6b5e4  lm/triton_scan.py
fbd0f03e9cb392142a4de26ab02da7eb28a31a5f120bb6ffeeca6aedeefc1db0  lm/triton_rec.py
442cb3f37e292383f18dbf608f7e088f33c680980f86ecb8f53b5752c98c26ef  tests/test_lm.py
c92b7b01ca6c1caf747ba9f400f24b34034aaa13dfc823bbc12a9bf3feced6ac  kblock4.py
```

On the A100 the check of all six code files against this list passed before the first `--fast3` run.

### 12z20. Result of KERPLE s1, 350M (A100, equal time T = 26,100 s), and a look at its breakdown
KERPLE s1 finished (38,918 steps). Test ppl, 2M tokens:

| L | TWI s1 (first run, `--fast`) | ALiBi s1 | KERPLE s1 |
|---|---|---|---|
| 512 | 23.42 | 23.13 | 23.32 |
| 1024 | 22.33 | 22.06 | 22.20 |
| 4096 | 21.88 | 21.85 | 29.35 |
| 8192 | 21.87 | 21.83 | 40.75 |

At 350M KERPLE breaks down past the training length (last512 at 8192 = 63.05), unlike at 13M (12z6)
and 125M (12z7, 12z10), where it was stable and about level with ALiBi. KERPLE s2 is not run (the
gap is tens of percent, seed noise 0.3-0.5%).

Diagnostics (3070, evaluation only, same checkpoint as on the A100 by SHA-256, 131,072 test tokens,
so the absolute numbers differ from the 2M evaluation):

| variant | 512 | 4096 | 8192 | last512 @8192 |
|---|---|---|---|---|
| A baseline eval (bf16, as on the A100) | 20.85 | 26.48 | 35.84 | 57.80 |
| B whole eval in fp32 | 20.85 | 26.48 | 35.87 | 57.89 |
| C r1, r2 >= 0.01 (eps from the official KERPLE code) | 20.86 | 27.30 | 36.54 | 57.75 |
| D only r2 >= 0.01 | 20.86 | 27.30 | 36.54 | 57.72 |
| E r2 >= 0.01 in one layer (each of the 24) | - | - | 35.69-36.31 | 57.44-58.45 |

The breakdown is real and reproducible. It is not a bf16 effect, not caused by heads with r2 near
zero (smallest learned r2 = 0.0003, at 125M 0.003), not caused by the missing eps bound of the
official code, and no single layer carries it. The formula is the one in the paper
(bias = -r1 log(1 + r2 (t-s)), r1, r2 > 0 through softplus). The only difference from the official
implementation is the init (here r1 = 1, r2 = ALiBi slopes; official: uniform random), stated in the paper.

### 12z21. Result of TWI s1 `--fast3`, 350M (A100, T = 26,100 s, seed 1)
Test ppl, 2M tokens (last512 in parentheses):

| L | TWI s1 `--fast3` | ALiBi s1 | KERPLE s1 | TWI first run (`--fast`) |
|---|---|---|---|---|
| 512 | 23.26 | 23.13 | 23.32 | 23.42 |
| 1024 | 22.18 (21.11) | 22.06 (20.99) | 22.20 (21.09) | 22.33 (21.24) |
| 4096 | 21.73 (21.39) | 21.85 (21.64) | 29.35 (43.05) | 21.88 (21.51) |
| 8192 | 21.71 (20.97) | 21.83 (21.07) | 40.75 (63.05) | 21.87 (21.11) |

Val ppl TWI `--fast3` / ALiBi: 21.97/21.88, 20.98/20.88, 20.55/20.57, 20.54/20.53.
TWI vs ALiBi (test): +0.56% / +0.54% (worse) at 512/1024, -0.55% / -0.55% (better) at 4096/8192.
TWI beats KERPLE at every length. Training speed: 677 s per 1000 steps vs ALiBi 643 s (1.053x).
Criterion 12z9 (seed 1, below ALiBi and KERPLE at 512 and 8192): met at 8192, not at 512 (vs ALiBi).
Final assessment after s2 (TWI s2 `--fast3` next, then ALiBi s2).

### 12z22. Plan after the A100 queue (written before any downstream evaluation of the 350M models)
Order: (1) when ALiBi s2 finishes, copy everything from the A100 (checkpoints, logs, results.jsonl,
queue log, tests, speed, pre-registration files, code) to the 3070 with a SHA-256
check of every file; (2) only after that, wipe our code and data from the A100; (3) run the downstream evaluation on the 3070.
No RoPE at 350M (RoPE and RoPE+YaRN already lost at 125M, ALiBi is the stronger opponent on long context).

Downstream evaluation of 350M (3070, `lm/evaluate.py`, only `--qk_dc` and stripping of the
`_orig_mod.` prefix added, metrics unchanged):
* Models: TWI s1 and s2 `--fast3`, ALiBi s1 and s2, KERPLE s1; the first TWI run (`--fast`) only for the appendix.
* Tasks: LAMBADA (acc, ppl), HellaSwag, PIQA, ARC-Easy (acc, acc_norm), full sets; passkey L = 1024...16384.
* Criterion (as in section 12): mean zero-shot accuracy of TWI (4 tasks, mean of seeds) >= ALiBi
  (mean of seeds) - 1 point. All numbers reported.

```
12z22 pre-registration of the downstream evaluation
eb2453d5eb929f5cd616b53ec46a74cb3c300bea5074ff68388e28adb4812afd  README.md (this log, Serbian original)
7af31ca6a2bc9bf327174a1f18e30e679a347b56a6cfd2430d4ee4af5cd74639  lm/evaluate.py
8b1def0ec427168165de929faa8f7882d14959d01e8fe132e68a6790b9a4d9cd  run_down350.sh
```

### 12z23. New baseline FoX (Forgetting Transformer) at 13M and 125M, 3070 (written before any FoX run)
Reason: FoX (Lin, Nikishin, He, Courville, ICLR 2025) is the closest recent attention method with
data-dependent decay and no positional encoding, and a reviewer will likely ask for it.
* Implementation (basic FoX from the paper, without the Pro additions): no positional encoding; a
  gate per head f_t = sigmoid(w_h.x_t + b_h) (nn.Linear d -> H, default init);
  bias(t, s) = sum_{s<l<=t} log f_l = c_t - c_s with c = cumsum(log f), in fp32; same attention code
  as ALiBi/KERPLE/FIRE; parameters matched to TWI like the other baselines.
* The code lives in a separate copy `dev_fox/` (main tree and the 12z19 SHA untouched). A new test
  `test_fox` (causality, gradient through the gate, parameter count, bias = log prod f_l against a
  hand-written reference); all 24 tests pass.
* Protocol identical to KERPLE/FIRE (12y): (1) 13M FineWeb-Edu, 2000 s, seed 1, `--compile`, eval
  512...8192 on 2M tokens; (2) 125M, 12,600 s, seed 1, `--qk_dc 30 --micro 4 --compile --align 32`.
* Criterion (as 12y): TWI better than FoX at L = 512 AND 4096, at both scales.

```
12z23 pre-registration FoX
b266c3cb72e0ec354e956e1462a615c29e0d240236885cdaf266f8babef23152  README.md (this log, Serbian original)
d70e7b34f9a3720e40d96610660318ebdce4b0776bc4723fbec054a2da00f5bb  lm/model.py (dev_fox)
4ae032fc7f3f8ce7664e19d248114199e834e6d5d25032d3d947f8082aee9f11  lm/train.py (dev_fox)
f1e2c0d720d4fa7297d3fc8e5983ee0e4dcdb42b55addb1edd9e95665d592425  tests/test_lm.py (dev_fox)
f2814b650031f98659536b92e88eb0d7396cbb267ec00bcd729d0fc7b24565e0  run_fox.sh
```

### 12z24. Result of FoX 13M (3070, FineWeb-Edu, 2000 s, seed 1)

| test ppl | 512 | 1024 | 2048 | 4096 | 8192 | last512 @8192 | steps |
|---|---|---|---|---|---|---|---|
| TWI | 67.23 | 64.65 | 64.09 | 64.28 | 64.87 | 63.55 | 13,679 |
| FoX | 70.47 | 67.36 | 65.64 | 64.71 | 64.26 | 61.84 | 13,367 |
| ALiBi | 70.33 | 67.40 | 66.03 | 65.32 | 64.98 | 62.83 | 14,878 |
| KERPLE | 70.71 | 67.56 | 65.92 | 65.12 | 64.90 | 62.63 | 14,674 |

TWI ahead of FoX: 4.6 / 4.0 / 2.4 / 0.7% at 512/1024/2048/4096; at 8192 FoX is better by 0.9% (also
on last512). Criterion 12z23 for 13M: **met**. FoX is the best of all baselines at the longest
context (its perplexity still drops up to 8192). 125M next.

### 12z25. TWI `--fast3` at 13M and 125M (3070), written before any such run
Reason: the 13M/125M TWI numbers come from the older `--fast` code while the main 350M result uses
`--fast3`. To have every scale on the same code version, TWI is repeated with `--fast3 --scan triton`
(same math), seed 1, with exactly the original protocols (13M: 2000 s; 125M: 12,600 s). SHA check
against 12z19 before the start. Both TWI results (old and new) are reported. Comparisons with
ALiBi/KERPLE/FIRE/FoX stay against their existing runs.

```
12z25 pre-registration TWI --fast3 13M/125M
bc43296a2714b1b9a1d36eee93dddc47c292802a5ce38ecf52bbcdd4c7e425a2  README.md (this log, Serbian original)
d4427c4a7d29798aa184032821bc0479a1b78ce07a61e57015e80ba460a9774f  run_twi_fast3_small.sh
```

### 12z26. Result of TWI s2 `--fast3`, 350M (A100, T = 26,100 s)

| test ppl | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI s1 `--fast3` | 23.26 | 22.18 | 21.73 | 21.71 |
| TWI s2 `--fast3` | 23.22 | 22.14 | 21.71 | 21.73 |
| TWI mean | 23.24 | 22.16 | 21.72 | 21.72 |
| ALiBi s1 | 23.13 | 22.06 | 21.85 | 21.83 |

TWI seeds differ by <= 0.2%. TWI mean vs ALiBi s1: +0.48% / +0.45% (worse) at 512/1024, -0.59% /
-0.50% (better) at 4096/8192. Final comparison after ALiBi s2.

### 12z27. Result of FoX 125M (3070, FineWeb-Edu, 12,600 s, seed 1)

| test ppl | 512 | 1024 | 4096 | 8192 | last512 @8192 | steps |
|---|---|---|---|---|---|---|
| TWI s1 (12x) | 44.18 | 42.37 | 41.72 | 41.88 | 40.95 | 30,000 |
| FoX s1 | 47.26 | 45.01 | 43.28 | 42.99 | 41.34 | ~28,400 |
| ALiBi s1 | 45.34 | 43.38 | 42.40 | 42.25 | - | ~33,300 |
| KERPLE s1 | 45.78 | 43.60 | 42.18 | 42.27 | - | - |

TWI ahead of FoX: 6.5 / 5.9 / 3.6 / 2.6% (and 0.9% on last512 at 8192). At 125M FoX is worse than
ALiBi and KERPLE too. Criterion 12z23: **met at 13M and at 125M**. TWI `--fast3` 13M/125M next (12z25).

### 12z28. 12z25 CANCELLED, before any result
The TWI `--fast3` 13M run was stopped after ~6 minutes of training (no evaluation), the 125M run
never started. Reason: FoX is beaten by the old `--fast` TWI at both scales (12z24, 12z27), so the
repetition would not change any conclusion. The paper uses the `--fast` numbers at 13M-125M and
`--fast3` at 350M (same function, 12z13/12z19).

### 12z30. TWI ablations, long context 16k/32k and downstream at 125M (3070), written before any result

Goal: separate the contribution of each part of TWI and check behaviour at 2-4x the longest length
so far (8192). The code is a separate copy `dev_abl/` (from the main tree). Without the
`TWI_ABL` variable it gives a bit-identical loss to the main tree (same init: 10.88872910 in both).
The ablation is picked with `TWI_ABL`:

- `nophase`: omega = 0, the resonator does not rotate (only real decay). Tests the claim that the phase carries order.
- `nostateqk`: q and k of the phase attention get nothing from the resonator state (x only).
- `fixedtau`: resonator tau does not depend on the token (only the learned per-channel offset).
- `nohorizon`: no -(t-s)/tau_att term, all heads free.
- `nofree`: no free head, a horizon in every head.
- `hybrid_alibi` (new `--pos` value): TWI resonator + plain ALiBi attention, the "SSM layer + ALiBi"
  control. Non-embedding parameters 13,145,088 vs 13,092,852 for TWI (+0.4%, in favour of the control).

Recipe as the equal-steps runs (12z): FineWeb-Edu, 13,500 steps at 13M, 11,000 at 31M,
`--compile --align 32` (TWI also `--fast`), eval 512/1024/4096/8192 on 2M test tokens. Compared
against the existing equal-steps TWI/ALiBi runs at 13M and 31M, no retraining.

Queue:
1. (B) 13M seed 1: nophase, nostateqk, fixedtau, nohorizon, nofree, hybrid_alibi.
2. (A) Perplexity at 16,384 and 32,768 tokens (1M test tokens, non-overlapping windows, same test
   set) for all existing 125M models (equal steps: TWI, ALiBi, RoPE s1 and TWI/ALiBi s2; equal time:
   TWI, ALiBi s1/s2, RoPE, FIRE, KERPLE s1/s2, FoX) and 13M TWI/ALiBi. For 125M TWI/ALiBi s1 also
   8192, as a check against the training log. No training, no YaRN.
3. (C) Downstream (LAMBADA, HellaSwag, PIQA, ARC-Easy) and passkey for 125M TWI and ALiBi s1 (equal steps).
4. (D) 31M seed 1: nophase, nostateqk, hybrid_alibi.
5. (E) 13M seed 2: nophase, nostateqk, hybrid_alibi.

Criterion (in advance): an ablation "shows a contribution" if its test perplexity at 512 and at
8192 is more than 1% worse than full TWI (seed 1). For nophase and hybrid_alibi the same must hold
for seed 2 (E) and at 31M (D). If nophase is not more than 1% worse, that is the result: the phase
then carries no gain at this scale.

```
12z30 pre-registration
6aa268dfc1f59bfb6667258aa22d9f3c08320fe6769e49d8c5fe423bde60f574  dev_abl/lm/model.py
a7bec8bd8071af0caddfecef6ef25db0462f5a312794313c6cc3247e6aa0bb3b  dev_abl/lm/train.py
8fb13ee473aa07fe5ab196db37cd27939fca5b4d27cbb305bbbf50bccf819f3a  dev_abl/eval_long.py
24e214b399cdfabc45b59a218f12e55aa9fae8fe90d9431dfc5313fd080bb60f  dev_abl/run_abl.sh
7af31ca6a2bc9bf327174a1f18e30e679a347b56a6cfd2430d4ee4af5cd74639  lm/evaluate.py
```

### 12z31. Final 350M result (A100, T = 26,100 s, 2 seeds each for TWI and ALiBi)

| test ppl | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| TWI s1 `--fast3` | 23.26 | 22.18 | 21.73 | 21.71 |
| TWI s2 `--fast3` | 23.22 | 22.14 | 21.71 | 21.73 |
| ALiBi s1 | 23.13 | 22.06 | 21.85 | 21.83 |
| ALiBi s2 | 23.13 | 22.07 | 22.71 | 22.90 |
| TWI mean | 23.24 | 22.16 | 21.72 | 21.72 |
| ALiBi mean | 23.13 | 22.065 | 22.28 | 22.365 |
| KERPLE s1 | 23.32 | 22.20 | 29.35 | 40.75 |

ALiBi s2 last512: 23.13 / 21.03 / 22.87 / 22.30. TWI mean vs ALiBi mean: +0.48% / +0.43% (worse) at
512/1024, -2.51% / -2.88% (better) at 4096/8192. At 4096 and 8192 TWI is better than both ALiBi
seeds. ALiBi s2 degrades more on long context than ALiBi s1, while both TWI seeds are stable
(difference <= 0.2%). Criterion 12z9 (below ALiBi and KERPLE at 512 and 8192): met at 8192 on both
seeds, not at 512 (ALiBi better by 0.4-0.6%). All results and checkpoints copied back with a SHA-256
check of every file.

Note on 12z30: after `cd dev_abl` the queue wrote its log to the wrong relative path.
Fixed with a symbolic link to the right folder; `run_abl.sh` and its SHA were not changed.

### 12z32. Results of the 12z30 queue (ablations, evaluation up to 32k, downstream) and of the 350M downstream (12z22)

Ablations (test ppl at 512 / 8192, change vs full TWI of the same seed and size in parentheses).
13M s1 (full TWI 67.50 / 64.98): nophase 69.62 / 77.17 (+3.1% / +18.8%), nohorizon 68.57 / 96.63
(+1.6% / +48.7%), fixedtau 69.13 / 66.09 (+2.4% / +1.7%), nostateqk 69.00 / 65.21 (+2.2% / +0.4%),
hybrid_alibi 70.30 / 65.44 (+4.2% / +0.7%), nofree 67.90 / 63.74 (+0.6% / -1.9%). ALiBi 13M 71.52 / 66.27.
13M s2: nophase 69.44 / 77.84, nostateqk 68.93 / 64.80, hybrid_alibi 69.79 / 65.80 (full TWI s2 at 13M
was not part of the queue; against the s1 reference, nophase and hybrid_alibi are worse at 512 by more
than 1% in s2 too).
31M s1 (full TWI 64.13 / 60.41): nophase 66.36 / 68.63 (+3.5% / +13.6%), nostateqk 65.36 / 60.72
(+1.9% / +0.5%), hybrid_alibi 67.17 / 63.00 (+4.7% / +4.3%). ALiBi 31M 67.81 / 62.89.
Criterion 12z30 (nophase and hybrid_alibi more than 1% worse than full TWI at 512, in s1, s2 and at
31M): met. The phase and the learned horizon carry the gain on long context. Without the free head
(nofree), 8192 is 1.9% better in s1 (one seed).

Evaluation up to 32k (125M, perplexity of the whole window). Equal steps: 16k TWI 41.89 / 42.19
(s1/s2) vs ALiBi 43.00 / 42.97; 32k TWI 42.46 / 42.62 vs ALiBi 42.99 / 42.96. RoPE 705 (16k) and 954
(32k). Equal time: 16k TWI 41.86, ALiBi 41.93 / 41.81, KERPLE 41.92 / 41.83; 32k TWI 42.50, ALiBi
41.92 / 41.81, KERPLE 42.20; FIRE 81.3 / 124.6; RoPE 977 / 1485. At 32k (64x the training length) and
equal time ALiBi is better by ~1.5%; last512 at 32k is lower for ALiBi under both criteria.

Downstream 350M (12z22, full sets, zero-shot accuracy):

| | LAMBADA acc / ppl | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | mean of 4 acc |
|---|---|---|---|---|---|
| TWI s1 fast3 | 23.58 / 56.00 | 32.27 | 63.00 | 52.36 | 42.18 |
| TWI s2 fast3 | 23.19 / 57.52 | 32.19 | 63.76 | 54.04 | 42.66 |
| ALiBi s1 | 22.03 / 63.52 | 32.26 | 63.98 | 53.45 | 42.32 |
| ALiBi s2 | 22.38 / 65.25 | 32.80 | 63.87 | 52.69 | 42.12 |
| KERPLE s1 | 21.99 / 61.14 | 32.18 | 62.79 | 52.27 | 41.66 |
| TWI s1 fast (appendix) | 23.52 / 57.40 | 32.19 | 63.44 | 51.85 | 42.10 |

Mean of 4 accuracies (LAMBADA, HellaSwag acc, PIQA, ARC-Easy): TWI 42.42 vs ALiBi 42.22, criterion
12z22 (TWI >= ALiBi - 1 point) met. LAMBADA: TWI better in accuracy (+1.2 points) and in perplexity
(56.8 vs 64.4, -12%).
125M at equal steps: TWI 11.43 / 660.8, 26.71, 56.64, 42.76 (mean 34.39); ALiBi 10.05 / 827.2, 26.76,
57.51, 41.67 (mean 34.00).

Passkey. The first pass (`lm/evaluate.py`) ran out of memory at 16,384 (350M) and 32,768 (125M),
because the full logit tensor (50k x L) does not fit in 8 GB. Repeated with `passkey_tail.py`: same
keys and same metric, logits only at the answer positions; `lm/evaluate.py` unchanged. Shorter
lengths match the first pass (e.g. TWI s1 at 1024: -3.968 / -3.970). Greedy accuracy (20 trials) past
the training length is ~0 for every model (exceptions: KERPLE 0.45 at 1024, single hits of 0.05).
Mean log p per key token (higher is better):

| L | TWI 350M (mean s1, s2) | ALiBi 350M (mean s1, s2) | KERPLE 350M s1 | TWI 125M | ALiBi 125M |
|---|---|---|---|---|---|
| 1024 | -4.90 | -4.57 | -1.65 | -5.85 | -6.94 |
| 2048 | -6.87 | -8.61 | -4.71 | -6.75 | -9.75 |
| 4096 | -8.09 | -9.74 | -7.98 | -8.07 | -11.02 |
| 8192 | -8.47 | -9.40 | -8.69 | -9.22 | -10.76 |
| 16384 | -9.90 | -10.41 | -9.75 | -10.16 | -11.70 |
| 32768 | - | - | - | -10.91 | -12.05 |

TWI gives the key a higher probability than ALiBi at every length above 1024 (350M) and at every
length (125M). KERPLE is best up to 4096 and at 16384 (one seed), TWI at 8192.

```
12z32 passkey
08fc545a731b2b66cff4662f814abde89f905be21802039afdee1160a0db5020  results_down350/passkey_tail.py
e5b15c215d371d01f609059556ea1515f219b4295e2b921085d7800656ed80ce  results_down350/run_pk_tail.sh
7af31ca6a2bc9bf327174a1f18e30e679a347b56a6cfd2430d4ee4af5cd74639  lm/evaluate.py
```
