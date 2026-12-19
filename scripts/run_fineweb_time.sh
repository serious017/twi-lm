#!/bin/bash
# FineWeb-Edu at equal training time on one RTX 3070 (8 GB), one job at a time.
#   13M: 2000 s, 31M: 2400 s, 125M: 12,600 s
# FoX needs the files in fox/, see run_fox.sh.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m lm.fineweb

EV13="--eval_L 512 1024 2048 4096 8192 --eval_tokens 2000000"
EV="--eval_L 512 1024 4096 8192 --eval_tokens 2000000"
fast() { [ "$1" = twi ] && echo "--fast"; }

# 13M
O=results_13m_fw; mkdir -p $O
for p in twi alibi kerple fire; do
  $PY -m lm.train --data fineweb_edu --pos $p --seed 1 --time_budget 2000 --compile $(fast $p) $EV13 \
    --out $O >> $O/log_$p.txt 2>&1
done

# 31M
O=results_35m_fw; mkdir -p $O
for p in twi alibi; do
  $PY -m lm.train --data fineweb_edu --pos $p --seed 1 --time_budget 2400 --d 512 --layers 8 --heads 8 \
    --d_state 168 --compile --align 32 $(fast $p) $EV13 --out $O >> $O/log_$p.txt 2>&1
done

# 125M (checkpoints every 20 min, --resume picks up after a crash)
O=results_125m_long2; mkdir -p $O
M125="--d 768 --layers 12 --heads 12 --d_state 128 --qk_dc 30 --micro 4 --compile --align 32"
run125() {  # run125 <pos> <seed>
  local log=$O/log_$1.txt; [ $2 = 2 ] && log=$O/log_$1_s2.txt
  $PY -m lm.train --data fineweb_edu --pos $1 --seed $2 --time_budget 12600 $M125 $(fast $1) \
    --val_every 1000 --ckpt_min 20 --resume $EV --out $O >> $log 2>&1
}
for p in twi alibi rope kerple fire; do run125 $p 1; done
for p in twi alibi kerple; do run125 $p 2; done
