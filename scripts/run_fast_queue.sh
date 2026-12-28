#!/usr/bin/env bash
# Sequential GPU queue. Reads runs/fast/queue.txt (lines "exp:split", '#' = comment) afresh after every job, so lines can be
# appended while it runs. Finished runs (test_result.json) are skipped, interrupted runs resume. One runner at a time (flock).
#   setsid nohup bash scripts/run_fast_queue.sh > runs/fast/runner.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."; export PYTHONPATH=src; mkdir -p runs/fast/logs
exec 9>/tmp/egfr_fast_queue.lock; flock -n 9 || { echo "runner already active"; exit 1; }
while true; do
  job=""
  while read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    e=${line%%:*}; s=${line##*:}
    [ -f "runs/fast/$e/split$s/test_result.json" ] && continue
    job="$e:$s"; break
  done < runs/fast/queue.txt
  [ -z "$job" ] && { echo "$(date '+%F %T') queue empty"; break; }
  e=${job%%:*}; s=${job##*:}
  for attempt in 1 2 3; do
    echo "$(date '+%F %T') start $job attempt $attempt"
    if python -u -m deeppatho_gen.fast_train --config configs/fast/$e/split$s.yaml >> runs/fast/logs/${e}_split$s.log 2>&1; then
      echo "$(date '+%F %T') done  $job: $(grep 'TEST slide' runs/fast/logs/${e}_split$s.log | tail -1)"; break
    fi
    echo "$(date '+%F %T') FAILED $job attempt $attempt"; sleep 30
  done
  [ ! -f "runs/fast/$e/split$s/test_result.json" ] && echo "$(date '+%F %T') GIVING UP on $job" && echo "# failed: $job" >> runs/fast/failed.txt && sed -i "s/^$job\$/# FAILED $job/" runs/fast/queue.txt
done
