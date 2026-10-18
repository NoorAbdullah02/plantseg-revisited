#!/usr/bin/env bash
# 2026-10-18 priority chain: A0 inference sweep -> A2 -> A1 (resume) -> inference sweeps of A1/A2
cd "$(dirname "$0")/.."
scripts/quick_val_tta.sh checkpoints/A0_baseline_s0/best_single_mIoU.pth
scripts/quick_val_tta.sh checkpoints/A0_baseline_s0/best_single_mAcc.pth
scripts/run_queue.sh configs/full/A2_logitadj.yaml configs/full/A1_clshead.yaml
for r in A2_logitadj_s0 A1_clshead_s0; do
  scripts/quick_val_tta.sh checkpoints/$r/best_single_mIoU.pth
  scripts/quick_val_tta.sh checkpoints/$r/best_single_mAcc.pth
done
echo "=== $(date) chain_best done"
