#!/usr/bin/env bash
# Like run_queue.sh, but retries a crashed run up to 3 times, resuming from its last checkpoint
# (e.g. after an intermittent "CUDA launch timed out" from the display watchdog).
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for c in "$@"; do
  name=$(basename "$c" .yaml)_s0
  for attempt in 1 2 3 4; do
    if [ -f "experiments/$name/summary.json" ]; then echo "done $name"; break; fi
    if [ $attempt -eq 4 ]; then echo "GIVING UP $name"; break; fi
    extra=""; [ -f "checkpoints/$name/last.pth" ] && extra="--resume"
    echo "=== $(date) start $name attempt $attempt $extra"
    $PY -m src.trainers.train --config "$c" $extra >> "logs/$name.log" 2>&1 || { echo "FAILED $name attempt $attempt"; sleep 30; }
  done
done
