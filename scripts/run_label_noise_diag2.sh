#!/bin/bash
# round 2: real-label reference + more shuffles/subsamples for tighter estimates
cd /home/hailey/DeepPATHO-Generalizability; L=runs/label_noise_diag/logs
PYTHONPATH=src ~/miniconda3/bin/python scripts/label_noise_diag.py real >> $L/real.log 2>&1 &
PYTHONPATH=src ~/miniconda3/bin/python scripts/label_noise_diag.py shuffle --nperm 10 >> $L/shuffle2.log 2>&1 &
PYTHONPATH=src ~/miniconda3/bin/python scripts/label_noise_diag.py samplesize --reps 5 >> $L/samplesize2.log 2>&1 &
wait; echo done > $L/ROUND2_DONE
