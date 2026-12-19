#!/bin/bash
# Learning-rate sweep at 31M, 11,000 steps. lr 1e-3 is the run in results_steps.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=results_lr31; mkdir -p $O
for lr in 5e-4 2e-3 3e-3; do
  for p in twi alibi; do
    n=${p}_lr$lr; extra="--compile --align 32"; [ $p = twi ] && extra="$extra --fast"
    $PY -m lm.train --data fineweb_edu --pos $p --seed 1 --steps 11000 --lr $lr --micro 4 \
      --d 512 --layers 8 --heads 8 --d_state 168 --val_every 1000 --ckpt_min 20 --resume \
      --eval_L 512 1024 4096 8192 --eval_tokens 2000000 --out $O/$n $extra >> $O/log_$n.txt 2>&1
  done
done
