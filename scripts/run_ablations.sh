#!/bin/bash
# Ablations at an equal number of steps, same recipe as run_equal_steps.sh.
# The variant is picked with TWI_ABL (see the top of lm/model.py). Without TWI_ABL the
# code path is the normal TWI model.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=results_abl; mkdir -p $O
r() {  # r <name> <pos> <steps> <ablation> <seed> [model args]
  local n=$1 p=$2 S=$3 abl=$4 s=$5; shift 5
  local extra="--compile --align 32"; [ $p = twi ] && extra="$extra --fast"
  TWI_ABL=$abl $PY -m lm.train --data fineweb_edu --pos $p --seed $s --steps $S "$@" --micro 4 \
    --val_every 1000 --ckpt_min 20 --resume --eval_L 512 1024 4096 8192 --eval_tokens 2000000 \
    --out $O/$n $extra >> $O/log_$n.txt 2>&1
}
M31="--d 512 --layers 8 --heads 8 --d_state 168"
for A in nophase nostateqk fixedtau nohorizon nofree; do r ${A}_13m twi 13500 $A 1; done
r hybrid_alibi_13m hybrid_alibi 13500 "" 1
for A in nophase nostateqk; do r ${A}_31m twi 11000 $A 1 $M31; done
r hybrid_alibi_31m hybrid_alibi 11000 "" 1 $M31
for A in nophase nostateqk; do r ${A}_13m_s2 twi 13500 $A 2; done
r hybrid_alibi_13m_s2 hybrid_alibi 13500 "" 2
