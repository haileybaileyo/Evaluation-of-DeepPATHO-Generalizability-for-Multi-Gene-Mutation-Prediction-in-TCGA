#!/bin/bash
# overnight label-noise diagnostics: 5 modes in parallel on one GPU, each resumable, one automatic retry on failure
cd /home/hailey/DeepPATHO-Generalizability
for m in abmil_curve shuffle samplesize topk synth; do
  ( for try in 1 2 3; do PYTHONPATH=src ~/miniconda3/bin/python scripts/label_noise_diag.py $m >> runs/label_noise_diag/logs/$m.log 2>&1 && break; echo "retry $try" >> runs/label_noise_diag/logs/$m.log; done ) &
done
wait; echo ALL_DONE > runs/label_noise_diag/logs/ALL_DONE
