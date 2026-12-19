#!/bin/bash
# FineWeb-Edu at an equal number of optimizer steps: 13M 13,500, 31M 11,000, 125M 30,000.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=results_steps; mkdir -p $O
r() {  # r <name> <pos> <steps> <seed> [model args]
  local n=$1 p=$2 S=$3 s=$4; shift 4
  local extra="--compile --align 32"; [ $p = twi ] && extra="$extra --fast"
  $PY -m lm.train --data fineweb_edu --pos $p --seed $s --steps $S "$@" --micro 4 \
    --val_every 1000 --ckpt_min 20 --resume --eval_L 512 1024 4096 8192 --eval_tokens 2000000 \
    --out $O/$n $extra >> $O/log_$n.txt 2>&1
}
M31="--d 512 --layers 8 --heads 8 --d_state 168"
M125="--d 768 --layers 12 --heads 12 --d_state 128 --qk_dc 30"
r twi_13m twi 13500 1
r alibi_13m alibi 13500 1
r twi_31m twi 11000 1 $M31
r alibi_31m alibi 11000 1 $M31
r twi_125m twi 30000 1 $M125
r alibi_125m alibi 30000 1 $M125
r rope_125m rope 30000 1 $M125
r twi_125m_s2 twi 30000 2 $M125
r alibi_125m_s2 alibi 30000 2 $M125
