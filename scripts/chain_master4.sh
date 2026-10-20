#!/usr/bin/env bash
# After phase 3: multi-seed for baseline A0 and the val-selected model A1 (pre-declared rule), then sweeps + ranking.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
sleep 30
while pgrep -f "bash scripts/chain_phase3.sh" > /dev/null; do sleep 120; done
scripts/run_queue_retry2.sh configs/full/A1_clshead_seed1.yaml configs/full/A0_baseline_seed1.yaml configs/full/A1_clshead_seed2.yaml configs/full/A0_baseline_seed2.yaml
for r in A1_clshead_seed1 A0_baseline_seed1 A1_clshead_seed2 A0_baseline_seed2; do
  for c in best_single_mIoU best_single_mAcc; do scripts/quick_val_tta.sh checkpoints/$r/$c.pth; done
done
$PY scripts/select_final.py > results/tables/val_ranking.txt 2>&1
echo "=== $(date) master4 done"
