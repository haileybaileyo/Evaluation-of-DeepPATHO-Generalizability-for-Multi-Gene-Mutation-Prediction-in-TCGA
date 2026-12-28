#!/bin/bash
# Limiting how far the backbone can move (2026-12-02). seed 42, curves only, otherwise identical to runs/ft3/q2_cosine_3e-6 (same patients, patches, val subset, cosine + 5% warmup, batch 64).
# Success criteria fixed BEFORE running: (1) val loss keeps falling after epoch 1 and ends near its minimum, (2) val patch AUC / patient wPRAUC better than the head-only control c0, (3) then confirm on 5 seeds.
cd /home/hailey/DeepPATHO-Generalizability
export PYTHONPATH=src FT2_MEM_FRACTION=0.45
PY=~/miniconda3/bin/python
COMMON="--splits 42 --epochs 20 --max-patches-per-slide 32 --eval-every 1.0 --eval-max-per-patient 64 --curve-only --select last --sched cosine --warmup-frac 0.05"
run() { tag=$1; shift; [ -f runs/overfit/ft/$tag/curve_done_42 ] && return; $PY scripts/egfr_uni2h_ft3.py $COMMON --out runs/overfit/ft/$tag "$@" > runs/overfit/ft/$tag.log 2>&1; echo "$(date) $tag exit $?"; }
run c0_head_only   --blocks 0 --lr 3e-6
run r1_last2blocks --blocks 2 --lr 3e-6
run r2_lora8       --lora-rank 8 --lr 1e-4
run r3_l2sp1e4     --full --lr 3e-6 --l2sp 1e4
run r4_l2sp1e3     --full --lr 3e-6 --l2sp 1e3
echo "$(date) queue finished"
