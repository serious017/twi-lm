# Results

Every run in the paper, one folder per experiment. Each training run appends one line to
`results.jsonl` with its arguments, the validation curve (`hist`), the number of steps and the test
perplexity at every evaluated length (`test_ppl`, and `test_ppl_last512` for the last 512 tokens of
each window). `log_*.txt` is the complete stdout of the run.

| folder | what | hardware |
|---|---|---|
| `wikitext103_13m_time` | WikiText-103, 13M, 2000 s per run | RTX 3070 |
| `wikitext103_13m_steps` | WikiText-103, 13M, 12,000 steps, includes NoPE | RTX 3070 |
| `fineweb_13m_time` | 13M, 2000 s: TWI, ALiBi, KERPLE, FIRE | RTX 3070 |
| `fineweb_13m_time_fox` | 13M, 2000 s: FoX | RTX 3070 |
| `fineweb_31m_time` | 31M, 2400 s: TWI, ALiBi | RTX 3070 |
| `fineweb_125m_time` | 125M, 12,600 s: TWI, ALiBi, RoPE, KERPLE, FIRE (two seeds where available) | RTX 3070 |
| `fineweb_125m_time_fox` | 125M, 12,600 s: FoX | RTX 3070 |
| `fineweb_equal_steps` | 13M 13,500, 31M 11,000 and 125M 30,000 steps | RTX 3070 |
| `lr_sweep_31m` | 31M, peak lr 5e-4, 2e-3, 3e-3 (1e-3 is in `fineweb_equal_steps`) | RTX 3070 |
| `ablations` | ablations at 13M and 31M, equal steps | RTX 3070 |
| `long_32k` | 125M and 13M checkpoints evaluated at 8k, 16k and 32k tokens | RTX 3070 |
| `a100_350m` | 350M, 26,100 s: ALiBi (2 seeds), KERPLE, and the first TWI run with `--fast` | A100 80 GB |
| `a100_350m_fast3` | 350M, 26,100 s: TWI with `--fast3` (2 seeds), kernel tests and block timing on the A100 | A100 80 GB |
| `downstream_350m` | LAMBADA, HellaSwag, PIQA, ARC-Easy for the 350M models (first lines of each log) | RTX 3070 |
| `downstream_125m` | the same tasks for the 125M equal-steps models | RTX 3070 |
| `passkey` | passkey retrieval up to 16k (350M) and 32k (125M) with `scripts/passkey_tail.py` | RTX 3070 |

The main 350M TWI numbers are the `--fast3` runs. The earlier TWI run with `--fast` computes the same
function but took fewer steps in the same time, it is reported in the appendix of the paper and its
downstream and passkey files carry the suffix `_fast_appendix`.

The full 350M passkey evaluation in `downstream_350m` runs out of memory at 16k tokens on the 8 GB
card, which is why `passkey` was produced with `scripts/passkey_tail.py`. Same metric, same keys.

Absolute paths of the training machine inside Python warnings and tracebacks were shortened to `./`.
Nothing else in the logs was touched.
