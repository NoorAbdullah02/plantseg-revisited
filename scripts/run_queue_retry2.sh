#!/usr/bin/env bash
# Retrying queue with explicit run names: <config basename>_s0, or <config basename> if it already encodes a seed.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for c in "$@"; do
  b=$(basename "$c" .yaml); case "$b" in *seed*) name=$b ;; *) name=${b}_s0 ;; esac
  for attempt in 1 2 3 4; do
    if [ -f "experiments/$name/summary.json" ]; then echo "done $name"; break; fi
    if [ $attempt -eq 4 ]; then echo "GIVING UP $name"; break; fi
    extra=""; [ -f "checkpoints/$name/last.pth" ] && extra="--resume"
    echo "=== $(date) start $name attempt $attempt $extra"
    $PY -m src.trainers.train --config "$c" --name "$name" $extra >> "logs/$name.log" 2>&1 || { echo "FAILED $name attempt $attempt"; sleep 30; }
  done
done
