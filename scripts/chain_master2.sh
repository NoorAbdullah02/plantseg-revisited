#!/usr/bin/env bash
# Master chain v2: wait for the training queue (A2->A3->A4), then VAL sweeps (incl. A2 prior-correction sweep), then phase 3.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sleep 30
while pgrep -f "bash scripts/run_queue_retry.sh" > /dev/null; do sleep 120; done
for c in best_single_mIoU best_single_mAcc; do
  CK=checkpoints/A2_logitadj_s0/$c.pth; [ -f $CK ] || continue
  for t in 0.25 0.5 0.75 1.0; do
    $PY -m src.evaluation.evaluate --ckpt $CK --split val --fusion single --fusions none single --no_boundary --flip --prior_t $t > logs/pt_A2_${c}_$t.log 2>&1 || echo "FAILED prior sweep $c $t"
  done
done
for r in A2_logitadj_s0 A3_sizeweight_s0 A4_boundaryweight_s0; do
  for c in best_single_mIoU best_single_mAcc; do
    [ -f results/eval/${r}__${c}__val__single_flip_ms/metrics.json ] || scripts/quick_val_tta.sh checkpoints/$r/$c.pth
  done
done
scripts/chain_phase3.sh
echo "=== $(date) master2 done"
