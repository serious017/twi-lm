#!/bin/bash
# FoX baseline. fox/ holds the two files that differ from lm/ (model.py with the forget gate and
# train.py with "fox" in --pos), plus the matching tests. They run from a copy of the repo.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=../twi-lm-fox
mkdir -p $F
cp -r twi lm $F/ && mkdir -p $F/tests && cp fox/lm/model.py fox/lm/train.py $F/lm/ && cp fox/tests/test_lm.py $F/tests/
ln -sfn "$PWD/datasets" $F/datasets
cd $F
$PY tests/test_lm.py
mkdir -p results_13m_fw results_125m_long2
$PY -m lm.train --data fineweb_edu --pos fox --seed 1 --time_budget 2000 --compile \
  --eval_L 512 1024 2048 4096 8192 --eval_tokens 2000000 --out results_13m_fw >> results_13m_fw/log_fox.txt 2>&1
$PY -m lm.train --data fineweb_edu --pos fox --seed 1 --time_budget 12600 --d 768 --layers 12 \
  --heads 12 --d_state 128 --qk_dc 30 --micro 4 --compile --align 32 --val_every 1000 --ckpt_min 20 --resume \
  --eval_L 512 1024 4096 8192 --eval_tokens 2000000 --out results_125m_long2 >> results_125m_long2/log_fox.txt 2>&1
