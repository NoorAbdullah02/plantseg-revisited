#!/usr/bin/env bash
# VAL-only post-training evaluation of finished runs (full GPU): scripts/post_eval.sh RUN [RUN ...]
# For each run: best single-fusion mIoU checkpoint -> single-scale full metrics, +flip, +multi-scale+flip (official ratios).
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for run in "$@"; do
  for ck in best_single_mIoU best_single_mAcc; do
    CK=checkpoints/$run/$ck.pth
    [ -f "$CK" ] || { echo "missing $CK"; continue; }
    F="--fusion single --fusions none single cls cls+pix"
    $PY -m src.evaluation.evaluate --ckpt $CK --split val $F > logs/eval_${run}_${ck}_ss.log 2>&1 || echo "FAILED eval $run $ck ss"
    $PY -m src.evaluation.evaluate --ckpt $CK --split val $F --flip --no_boundary > logs/eval_${run}_${ck}_flip.log 2>&1 || echo "FAILED eval $run $ck flip"
    $PY -m src.evaluation.evaluate --ckpt $CK --split val $F --flip --no_boundary --scales 0.5 0.75 1.0 1.25 1.5 1.75 > logs/eval_${run}_${ck}_ms.log 2>&1 || echo "FAILED eval $run $ck ms"
    echo "=== $(date) evaluated $run $ck"
  done
done
