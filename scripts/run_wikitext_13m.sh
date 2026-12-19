#!/bin/bash
# WikiText-103, 13M models, trained on 512 tokens.
#   equal time: 2000 s of pure training per run (TWI, ALiBi, RoPE)
#   equal steps: 12,000 steps, also gives the NoPE reference
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m lm.data

O=results_lm_time
mkdir -p $O
for s in 1 2; do
  $PY -m lm.train --pos twi   --seed $s --time_budget 2000 --fast --compile --out $O >> $O/log_twi_s$s.txt 2>&1
  $PY -m lm.train --pos alibi --seed $s --time_budget 2000 --compile --out $O >> $O/log_alibi_s$s.txt 2>&1
done
$PY -m lm.train --pos rope --seed 1 --time_budget 2000 --compile --out $O >> $O/log_rope_s1.txt 2>&1

O=results_lm
mkdir -p $O
for p in twi rope alibi nope; do
  $PY -m lm.train --pos $p --seed 1 --steps 12000 --out $O >> $O/log_${p}_s1.txt 2>&1
done
# seed 2 was run later with torch.compile (and FlexAttention for TWI), same math
$PY -m lm.train --pos twi --seed 2 --steps 12000 --flex --compile --out $O >> $O/log_twi_s2.txt 2>&1
for p in rope alibi nope; do
  $PY -m lm.train --pos $p --seed 2 --steps 12000 --compile --out $O >> $O/log_${p}_s2.txt 2>&1
done
