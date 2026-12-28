#!/bin/bash
# Re-tuning queue (prof 11/19): split 42 only, curve-only, 20 "epochs" of 32 patches per training slide, eval once per epoch on <=64 patches/patient, test logged for looking only.
# One change at a time:  Q1 const 3e-6  ->  Q2 cosine(+5% warmup) 3e-6 (schedule effect)  ->  Q3 cosine 1e-5 (lr level).  Sequential on the shared GPU.
cd /home/hailey/DeepPATHO-Generalizability
COMMON="--full --splits 42 --epochs 20 --max-patches-per-slide 32 --eval-every 1.0 --eval-max-per-patient 64 --log-test --curve-only --select last"
run() { tag=$1; shift; [ -f runs/ft3/$tag/curve_done_42 ] && return; FT2_MEM_FRACTION=0.45 PYTHONPATH=src ~/miniconda3/bin/python scripts/egfr_uni2h_ft3.py $COMMON --out runs/ft3/$tag "$@" > runs/ft3/$tag.log 2>&1; }
run q1_const_3e-6      --lr 3e-6 --sched const
run q2_cosine_3e-6     --lr 3e-6 --sched cosine --warmup-frac 0.05
run q3_cosine_1e-5     --lr 1e-5 --sched cosine --warmup-frac 0.05
