#!/usr/bin/env bash
# Run experiment configs sequentially (resumable): scripts/run_queue.sh cfg1.yaml cfg2.yaml ...
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for c in "$@"; do
  name=$(basename "$c" .yaml)_s0
  if [ -f "experiments/$name/summary.json" ]; then echo "skip $name (done)"; continue; fi
  extra=""; [ -f "checkpoints/$name/last.pth" ] && extra="--resume"
  echo "=== $(date) start $name $extra"
  $PY -m src.trainers.train --config "$c" $extra > "logs/$name.log" 2>&1 || echo "FAILED $name (see logs/$name.log)"
  echo "=== $(date) end $name"
done
