#!/bin/bash
# Overfitting follow-ups (2026-12-01), sequential on the shared GPU. seed 42, curves only. ft3 runs change ONE thing vs runs/ft3/q2_cosine_3e-6.
cd /home/hailey/DeepPATHO-Generalizability
export PYTHONPATH=src FT2_MEM_FRACTION=0.45
PY=~/miniconda3/bin/python
COMMON="--full --splits 42 --epochs 20 --max-patches-per-slide 32 --eval-every 1.0 --eval-max-per-patient 64 --curve-only --select last --lr 3e-6 --sched cosine --warmup-frac 0.05"
[ -f runs/overfit/inception_cosine_1e-4/done ] || $PY scripts/overfit/inception_curve.py > runs/overfit/inception.log 2>&1
echo "$(date) inception exit $?"
run() { tag=$1; shift; [ -f runs/overfit/ft/$tag/curve_done_42 ] && return; $PY scripts/egfr_uni2h_ft3.py $COMMON --out runs/overfit/ft/$tag "$@" > runs/overfit/ft/$tag.log 2>&1; echo "$(date) $tag exit $?"; }
mkdir -p runs/overfit/ft
run q4_batch256 --accum 4
run q5_headwd10 --head-wd 10
echo "$(date) queue finished"
