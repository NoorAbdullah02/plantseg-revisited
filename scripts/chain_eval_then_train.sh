#!/usr/bin/env bash
# After the active training queue ends: val evals of A0-A2, then train A3/A4, then val evals of A3/A4.
cd "$(dirname "$0")/.."
sleep 30
while pgrep -f "bash scripts/run_queue.sh" > /dev/null; do sleep 120; done
scripts/post_eval.sh A0_baseline_s0 A1_clshead_s0 A2_logitadj_s0
scripts/run_queue.sh configs/full/A3_sizeweight.yaml configs/full/A4_boundaryweight.yaml
scripts/post_eval.sh A3_sizeweight_s0 A4_boundaryweight_s0
echo "=== $(date) chain done"
