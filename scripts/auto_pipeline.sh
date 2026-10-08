#!/usr/bin/env bash
# Phase C -> D/E chaining: wait for the pilot queue, select backbone by the pre-declared VAL rule, run full experiments.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
while pgrep -f "run_queue.sh configs/pilot" > /dev/null; do sleep 60; done
echo "=== $(date) pilots finished"
$PY scripts/select_backbone.py || { echo "selection failed"; exit 1; }
scripts/run_queue.sh configs/full/A0_baseline.yaml configs/full/A1_clshead.yaml configs/full/A2_logitadj.yaml
echo "=== $(date) auto pipeline done"
