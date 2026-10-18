#!/usr/bin/env bash
# Master chain (replaces chain_phase2/3): after chain_best -> A2 (resume) -> A3 -> A4 -> sweeps -> phase 3.
cd "$(dirname "$0")/.."
sleep 30
while pgrep -f "bash scripts/chain_best.sh" > /dev/null; do sleep 120; done
scripts/run_queue_retry.sh configs/full/A1_clshead.yaml configs/full/A2_logitadj.yaml configs/full/A3_sizeweight.yaml configs/full/A4_boundaryweight.yaml
for r in A2_logitadj_s0 A3_sizeweight_s0 A4_boundaryweight_s0; do
  for c in best_single_mIoU best_single_mAcc; do
    [ -f results/eval/${r}__${c}__val__single_flip_ms/metrics.json ] || scripts/quick_val_tta.sh checkpoints/$r/$c.pth
  done
done
scripts/chain_phase3.sh
echo "=== $(date) master done"
