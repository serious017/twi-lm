https://github.com/user-attachments/assets/54842b2a-00b2-425b-a393-b17fe4a81aa9

# TWI: Temporal Wave Intelligence

**Patent pending.** The method in this repository is the subject of Serbian patent application P-2026/1507.

Code, training logs and raw results for the paper
*Temporal Wave Intelligence: Damped Complex Resonators and Phase-Coherent Attention for Language Models Without Positional Embeddings*.

TWI is a decoder-only language model with no positional embedding. Each block has a bank of damped
complex resonators followed by an attention layer that reads the resonator state. Word order is
carried by the phase of the resonators and by a distance penalty whose length every query picks
for itself. All models in the paper are trained on 512-token sequences and tested on up to
32,768 tokens.

## The block in two equations

Every resonator channel n keeps a complex state

```
h_n(t) = rho_n(t) * exp(i * omega_n) * h_n(t-1) + u_n(t),     rho_n(t) = exp(-1 / tau_n(t))
```

where the memory time `tau_n(t)` depends on the current token and the period `lambda_n = 2*pi/omega_n`
is learned. The input `u_n(t)` is scaled by `sqrt(1 - rho^2)` so that every channel has the same energy,
and its mean is removed per channel ("AC coupling").

The attention score between query t and key s is

```
e(t, s) = kappa * Re<q_t, conj(k_s)>  -  (t - s) / tau_att(t)
```

with queries and keys built from both the resonator state and the token, and a horizon `tau_att(t)`
that comes from the query token. One head per layer has no horizon at all. The distance term is
folded exactly into the dot product (three base-64 digits of the key position, see
`qk_bias_augment` in `lm/model.py`), so training and inference use a stock FlashAttention kernel.

<p align="center">
  <img src="assets/twi_block.png" alt="One TWI block" width="460">
</p>

## Results at a glance

FineWeb-Edu test perplexity, trained on 512 tokens. Lower is better.

| | L = 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| 125M, 30,000 steps, TWI (2 seeds) | **44.56** | **42.73** | **42.01** | **42.12** |
| 125M, 30,000 steps, ALiBi (2 seeds) | 46.53 | 44.46 | 43.44 | 43.29 |
| 350M, 26,100 s on A100, TWI (2 seeds) | 23.24 | 22.16 | **21.72** | **21.72** |
| 350M, 26,100 s on A100, ALiBi (2 seeds) | **23.13** | **22.07** | 22.28 | 22.37 |

At 350M TWI also lowers LAMBADA perplexity from 64.39 to 56.76. The two TWI seeds at 350M are within
0.2% of each other at every length. The full set of baselines (RoPE with YaRN, KERPLE, FIRE, FoX,
NoPE), the ablations, the 16k/32k evaluation and the passkey test are in the paper, and every number
there can be traced to a file under `results/`.

### Perplexity against context length, 125M

<p align="center">
  <img src="assets/perplexity_125m.png" alt="125M test perplexity against evaluation length" width="100%">
</p>

Same training time for every model. Only TWI, ALiBi, KERPLE and FoX keep working past the training length. TWI is lowest at every length.

### Equal number of steps, 125M

<p align="center">
  <img src="assets/equal_steps_125m.png" alt="125M validation perplexity over 30,000 steps" width="100%">
</p>

Validation perplexity over 30,000 steps. TWI pulls ahead of ALiBi early and stays about 3.5 to 5% ahead with both seeds.

### Learning-rate sweep, 31M

<p align="center">
  <img src="assets/lr_sweep_31m.png" alt="Learning-rate sweep for TWI and ALiBi at 31M" width="100%">
</p>

Both models get the same four learning rates. TWI is better at every rate, so the gap does not come from tuning.

### What each part contributes, 13M

<p align="center">
  <img src="assets/ablations_13m.png" alt="Ablations of the TWI block at 13M" width="100%">
</p>

Removing the phase or the learned horizon costs the most on long context. A resonator in front of plain ALiBi attention does not get the same result.

## Layout

```
twi/        resonator layers and the chunked complex scan
lm/         language model: TWI and all baselines, training, evaluation, Triton kernels
fox/        the two files that turn lm/ into the FoX baseline, plus its tests
tests/      unit tests (causality, exact bias folding, scan gradients, fused kernels)
scripts/    one shell script per experiment, long-context and passkey eval, figures
results/    results.jsonl and the full training log of every run in the paper
assets/     the video (twi_video.mp4), the banner and the figures shown on this page
data/       checksums of the data we trained on
LAB_LOG.md  the dated lab log with every pre-registered plan and criterion
```

## Setup

```bash
python -m venv twi-env && source twi-env/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/test_lm.py
```

The CUDA-only tests are skipped when there is no GPU. Data is downloaded and tokenized by

```bash
python -m lm.data       # WikiText-103
python -m lm.fineweb    # FineWeb-Edu sample/10BT, files 000-004 for training, 013 for val/test
```

and the token files can be checked against `data/SHA256SUMS.md`.

## Training a model

```bash
# 13M TWI on FineWeb-Edu, 13,500 steps, evaluated at 512 to 8192 tokens
python -m lm.train --data fineweb_edu --pos twi --seed 1 --steps 13500 --fast --compile --align 32 \
    --eval_L 512 1024 4096 8192 --eval_tokens 2000000 --out results_demo
```

`--pos` picks the model: `twi`, `alibi`, `rope`, `nope`, `kerple`, `fire`, `hybrid` (resonator +
RoPE attention) or `hybrid_alibi`. `--time_budget` trains for a fixed number of seconds instead of
steps, with the cosine schedule running on the clock. `--fast`, `--fast2` and `--fast3` are faster
implementations of the same function (fused projections, a permute-free layout and fused Triton
kernels for the recurrence). The tests check them against the reference path in fp32 and fp64.

## Reproducing the paper

| script | paper |
|---|---|
| `scripts/run_wikitext_13m.sh` | WikiText-103 table, NoPE reference |
| `scripts/run_fineweb_time.sh` | equal-time tables at 13M, 31M and 125M |
| `scripts/run_fox.sh` | FoX rows |
| `scripts/run_equal_steps.sh` | equal-steps table, 125M curves |
| `scripts/run_lr_sweep.sh` | learning-rate sweep |
| `scripts/run_350m.sh` | 350M table and curves (A100) |
| `scripts/run_ablations.sh` | ablation table |
| `scripts/run_eval.sh` | 16k/32k perplexity, zero-shot tasks, passkey |
| `scripts/figures.py`, `scripts/figures_ablation_passkey.py` | figures 2, 3 and 6-15 |

All runs up to 125M were done on a single RTX 3070 (8 GB), one job at a time, so that equal time
means the same thing for every model. The 350M runs used one A100 80 GB. Checkpoints are not in the
repository because of their size.

## A few things worth knowing

The ablations live in the main model file and are switched on with an environment variable, for
example `TWI_ABL=nophase python -m lm.train ...`. Without it the code path is the plain TWI model.

`scripts/eval_long.py` imports the model from `--root`, so the FoX checkpoints have to be evaluated
from the FoX copy that `run_fox.sh` creates.

Log messages and `--help` texts are in Serbian. The
figure script parses the logs as they are, so we left them alone. Comments and docs are in English.

In the logs we only shortened absolute paths of the training machine inside Python warnings and
tracebacks. Everything else is exactly what the runs printed.
