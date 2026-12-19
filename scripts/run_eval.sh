#!/bin/bash
# Evaluation of saved checkpoints, no training: 16k/32k perplexity, zero-shot tasks, passkey.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results_long32k results_down350 results_down125

# 125M (equal steps) at 32 and 64 times the training length
EL="$PY -I scripts/eval_long.py --root . --out results_long32k/results.jsonl --d 768 --layers 12 --heads 12 --qk_dc 30"
for p in twi alibi; do
  $EL --L 8192 16384 32768 --ckpt results_steps/${p}_125m/ckpt/${p}_s1.pt --pos $p --name steps_${p}_s1 >> results_long32k/log.txt 2>&1
done

# zero-shot tasks, 350M
M350="--d 1024 --layers 24 --heads 16 --d_state 128 --ctx 512 --align 32 --qk_dc 30"
for c in twi_s1 twi_s2 alibi_s1 alibi_s2 kerple_s1; do
  $PY -m lm.evaluate --ckpt results_350m/ckpt/$c.pt --pos ${c%_s*} $M350 \
    --tasks lambada hellaswag piqa arc_easy --out results_down350/$c.json > results_down350/log_$c.txt 2>&1
done

# passkey up to the full length (only the answer positions get logits, so 16k fits in 8 GB)
for c in twi_s1 twi_s2 alibi_s1 alibi_s2 kerple_s1; do
  $PY -I scripts/passkey_tail.py --ckpt results_350m/ckpt/$c.pt --pos ${c%_s*} $M350 --tasks passkey \
    --passkey_L 1024 2048 4096 8192 16384 --out results_down350/pk_$c.jsonl > results_down350/log_pk_$c.txt 2>&1
done
M125="--d 768 --layers 12 --heads 12 --d_state 128 --ctx 512 --align 32 --qk_dc 30"
for p in twi alibi; do
  $PY -I scripts/passkey_tail.py --ckpt results_steps/${p}_125m/ckpt/${p}_s1.pt --pos $p $M125 --tasks passkey \
    --out results_down125/pk_$p.jsonl > results_down125/log_pk_$p.txt 2>&1
done
