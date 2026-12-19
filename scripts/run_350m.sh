#!/bin/bash
# 350M on one A100 80 GB, 26,100 s of pure training per run, batch 64 x 512.
# TWI uses the fused Triton kernels (--fast3). tests/test_lm.py has to pass on the machine first.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY tests/test_lm.py
O=results_350m; mkdir -p $O
COMMON="--data fineweb_edu --time_budget 26100 --batch 64 --micro 1 --d 1024 --layers 24 --heads 16 \
  --d_state 128 --qk_dc 30 --lr 1e-3 --val_every 1000 --ckpt_min 20 --resume \
  --eval_L 512 1024 4096 8192 --eval_tokens 2000000 --compile --align 32"
for s in 1 2; do
  $PY -m lm.train --pos twi --seed $s $COMMON --fast3 --scan triton --out $O >> $O/log_twi_s$s.txt 2>&1
  $PY -m lm.train --pos alibi --seed $s $COMMON --out $O >> $O/log_alibi_s$s.txt 2>&1
done
$PY -m lm.train --pos kerple --seed 1 $COMMON --out $O >> $O/log_kerple_s1.txt 2>&1
