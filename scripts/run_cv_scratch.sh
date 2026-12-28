#!/usr/bin/env bash
# Arm A: from-scratch models on new patient splits, one run at a time.
# Sequential on purpose (the GPU is shared). Resumable: a finished run (test_result.json
# exists) is skipped, and an interrupted run resumes from its resume_checkpoint.pt.
#
#   setsid nohup bash scripts/run_cv_scratch.sh > runs/egfr_cv_scratch/runner.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p runs/egfr_cv_scratch/logs

exec 9>/tmp/egfr_cv_scratch.lock
flock -n 9 || { echo "another runner is already active; exiting"; exit 1; }

for s in 43 44 45 46; do
  for m in mma inception; do
    out=runs/egfr_cv_scratch/$m/split$s
    cfg=configs/egfr_cv_scratch/$m/split$s.yaml
    if [ -f "$out/test_result.json" ]; then echo "$(date '+%F %T') skip $m split$s (done)"; continue; fi
    mod=deeppatho_gen.egfr_stratified_train
    [ "$m" = inception ] && mod=deeppatho_gen.inception_v3_egfr_train
    for attempt in 1 2 3; do
      echo "$(date '+%F %T') start $m split$s attempt $attempt"
      if python -u -m "$mod" --config "$cfg" >> "runs/egfr_cv_scratch/logs/${m}_split${s}.log" 2>&1; then
        echo "$(date '+%F %T') done  $m split$s"; break
      fi
      echo "$(date '+%F %T') FAILED $m split$s attempt $attempt"
      sleep 30
    done
  done
done
echo "$(date '+%F %T') all runs finished"
