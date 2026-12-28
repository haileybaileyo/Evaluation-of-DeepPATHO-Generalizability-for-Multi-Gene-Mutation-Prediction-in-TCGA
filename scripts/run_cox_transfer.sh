#!/usr/bin/env bash
# Pilot: Cox pretraining -> EGFR, one run at a time (the GPU is shared). Resumable and skip-if-done.
#   usage: bash scripts/run_cox_transfer.sh mma:42 inception:42
#   background:  mkdir -p runs/cox_transfer && setsid nohup bash scripts/run_cox_transfer.sh mma:42 inception:42 \
#                  > runs/cox_transfer/runner.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p runs/cox_transfer/logs

exec 9>/tmp/egfr_cox_transfer.lock
flock -n 9 || { echo "another cox-transfer runner is active; exiting"; exit 1; }

run() {  # run <module> <config> <done-file> <log-name>
  local mod=$1 cfg=$2 done=$3 name=$4
  if [ -f "$done" ]; then echo "$(date '+%F %T') skip $name (done)"; return 0; fi
  for attempt in 1 2 3; do
    echo "$(date '+%F %T') start $name attempt $attempt"
    if python -u -m "$mod" --config "$cfg" >> "runs/cox_transfer/logs/$name.log" 2>&1; then
      echo "$(date '+%F %T') done  $name"; return 0
    fi
    echo "$(date '+%F %T') FAILED $name attempt $attempt"; sleep 30
  done
  return 1
}

for pair in "$@"; do
  m=${pair%%:*}; s=${pair##*:}
  egfr_mod=deeppatho_gen.egfr_stratified_train
  [ "$m" = inception ] && egfr_mod=deeppatho_gen.inception_v3_egfr_train
  run deeppatho_gen.cox_pretrain "configs/cox_pretrain/${m}_split${s}.yaml" "runs/cox_pretrain/$m/split$s/results.json" "pretrain_${m}_split${s}" || continue
  for v in frozen full; do
    run "$egfr_mod" "configs/egfr_cox_transfer/$m/split${s}_${v}.yaml" "runs/egfr_cox_transfer/$m/split${s}_${v}/test_result.json" "egfr_${m}_split${s}_${v}"
  done
done
echo "$(date '+%F %T') all requested runs finished"
