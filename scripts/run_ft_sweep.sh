#!/usr/bin/env bash
# Sequential GPU queue for the full UNI2-h fine-tune lr sweep (prof 11/13: lr sweep FIRST, one change at a time).
# runs/ft_sweep/queue.txt, one job per line "lr:splits" (splits comma-separated, e.g. 3e-7:42  or  1e-7:42,43,44,45,46). Re-read after every job, so lines can be appended while it runs.
# Everything except --lr is identical to the 11/12 run (all backbone params, head-lr 1e-3, batch 64, 3 epochs). Output runs/ft_sweep/lr<lr>/ ; one runner at a time (flock).
#   setsid nohup bash scripts/run_ft_sweep.sh > runs/ft_sweep/runner.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."; export PYTHONPATH=src; mkdir -p runs/ft_sweep/logs
exec 9>/tmp/egfr_ft_sweep.lock; flock -n 9 || { echo "runner already active"; exit 1; }
while true; do
  job=""
  while read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    lr=${line%%:*}; sp=${line##*:}
    [ -f "runs/ft_sweep/lr$lr/done_${sp//,/_}" ] && continue
    job="$line"; break
  done < runs/ft_sweep/queue.txt
  [ -z "$job" ] && { echo "$(date '+%F %T') queue empty"; break; }
  lr=${job%%:*}; sp=${job##*:}; mkdir -p runs/ft_sweep/lr$lr
  for attempt in 1 2 3; do
    echo "$(date '+%F %T') start $job attempt $attempt"
    if python -u scripts/egfr_uni2h_ft.py --full --lr $lr --epochs 3 --splits ${sp//,/ } --out runs/ft_sweep/lr$lr >> runs/ft_sweep/logs/lr$lr.log 2>&1; then
      touch runs/ft_sweep/lr$lr/done_${sp//,/_}; echo "$(date '+%F %T') done  $job"; break
    fi
    echo "$(date '+%F %T') FAILED $job attempt $attempt"; sleep 60
  done
  [ ! -f "runs/ft_sweep/lr$lr/done_${sp//,/_}" ] && echo "$(date '+%F %T') GIVING UP on $job" && sed -i "s/^$job\$/# FAILED $job/" runs/ft_sweep/queue.txt
done
