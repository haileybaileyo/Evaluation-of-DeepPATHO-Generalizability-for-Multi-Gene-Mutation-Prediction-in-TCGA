#!/usr/bin/env bash
# Overfitting experiments on the full UNI2-h fine-tune (scripts/egfr_uni2h_ft2.py). Queue runs/ft2/queue.txt, one job per line "tag|lr|extra args|splits(comma)" ('#' = comment), re-read after every job.
# Waits (blocking flock) for the lr-sweep runner to release the GPU lock, so the two queues never run at the same time.
#   setsid nohup bash scripts/run_ft2_queue.sh > runs/ft2/runner.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."; export PYTHONPATH=src; mkdir -p runs/ft2/logs
exec 9>/tmp/egfr_ft_sweep.lock; flock 9   # same lock as run_ft_sweep.sh (blocking)
echo "$(date '+%F %T') got GPU lock"
while true; do
  job=""
  while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    IFS='|' read -r tag lr extra sp <<< "$line"
    [ -f "runs/ft2/$tag/done_${sp//,/_}" ] && continue
    job="$line"; break
  done < runs/ft2/queue.txt
  [ -z "$job" ] && { echo "$(date '+%F %T') queue empty"; break; }
  IFS='|' read -r tag lr extra sp <<< "$job"; mkdir -p runs/ft2/$tag
  for attempt in 1 2 3; do
    echo "$(date '+%F %T') start $job attempt $attempt"
    if python -u scripts/egfr_uni2h_ft2.py --full --lr $lr $extra --splits ${sp//,/ } --out runs/ft2/$tag >> runs/ft2/logs/$tag.log 2>&1; then
      touch runs/ft2/$tag/done_${sp//,/_}; echo "$(date '+%F %T') done  $job"; break
    fi
    echo "$(date '+%F %T') FAILED $job attempt $attempt"; sleep 300
  done
  [ ! -f "runs/ft2/$tag/done_${sp//,/_}" ] && echo "$(date '+%F %T') GIVING UP on $job" && echo "# FAILED $job" >> runs/ft2/queue.txt
  # a failed job is skipped by marking it done-less but moving on: mark to avoid an infinite loop
  [ ! -f "runs/ft2/$tag/done_${sp//,/_}" ] && touch runs/ft2/$tag/done_${sp//,/_}.failed && touch runs/ft2/$tag/done_${sp//,/_}
done
