#!/usr/bin/env bash
# Phase 2: after chain_best.sh ends, train A3/A4 then run their val sweeps.
cd "$(dirname "$0")/.."
sleep 30
while pgrep -f "bash scripts/chain_best.sh" > /dev/null; do sleep 120; done
scripts/run_queue.sh configs/full/A3_sizeweight.yaml configs/full/A4_boundaryweight.yaml
for r in A3_sizeweight_s0 A4_boundaryweight_s0; do
  scripts/quick_val_tta.sh checkpoints/$r/best_single_mIoU.pth
  scripts/quick_val_tta.sh checkpoints/$r/best_single_mAcc.pth
done
echo "=== $(date) phase2 done"
