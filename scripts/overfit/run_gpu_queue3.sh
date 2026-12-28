#!/bin/bash
# 5-seed confirmation (seeds 43-46; seed 42 already done) of: head only (c0), last 2 blocks (r1), and the baseline full fine-tune q2 (new dir, same settings as runs/ft3/q2_cosine_3e-6 minus --log-test).
cd /home/hailey/DeepPATHO-Generalizability
export PYTHONPATH=src FT2_MEM_FRACTION=0.45
PY=~/miniconda3/bin/python
COMMON="--epochs 20 --max-patches-per-slide 32 --eval-every 1.0 --eval-max-per-patient 64 --curve-only --select last --sched cosine --warmup-frac 0.05"
$PY scripts/egfr_uni2h_ft3.py $COMMON --splits 43 44 45 46 --out runs/overfit/ft/c0_head_only --blocks 0 --lr 3e-6 > runs/overfit/ft/c0_head_only_s43-46.log 2>&1; echo "$(date) c0 exit $?"
$PY scripts/egfr_uni2h_ft3.py $COMMON --splits 43 44 45 46 --out runs/overfit/ft/r1_last2blocks --blocks 2 --lr 3e-6 > runs/overfit/ft/r1_last2blocks_s43-46.log 2>&1; echo "$(date) r1 exit $?"
$PY scripts/egfr_uni2h_ft3.py $COMMON --splits 43 44 45 46 --out runs/overfit/ft/q2_seeds43-46 --full --lr 3e-6 > runs/overfit/ft/q2_seeds43-46.log 2>&1; echo "$(date) q2 exit $?"
echo "$(date) queue finished"
