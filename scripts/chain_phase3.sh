#!/usr/bin/env bash
# Phase 3 (VAL only): image-level classifiers -> seg+classifier fusion sweeps -> ensemble sweep.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sleep 30
while pgrep -f "bash scripts/chain_(best|phase2).sh" > /dev/null; do sleep 120; done
echo "=== $(date) phase3 start"
[ -f experiments/C0_cnb384/summary.json ] || $PY -m src.trainers.train_cls --backbone convnext_base.fb_in22k_ft_in1k_384 --res 384 --epochs 30 --bs 16 --accum 2 --name C0_cnb384 > logs/C0_cnb384.log 2>&1 || echo "FAILED C0"
[ -f experiments/C1_cnl384/summary.json ] || $PY -m src.trainers.train_cls --backbone convnext_large.fb_in22k_ft_in1k_384 --res 384 --epochs 30 --bs 8 --accum 4 --name C1_cnl384 > logs/C1_cnl384.log 2>&1 || echo "FAILED C1"
EXT=""; for c in C0_cnb384 C1_cnl384; do [ -f experiments/$c/val_probs.csv ] && EXT="$EXT experiments/$c/val_probs.csv"; done
F="--split val --fusion cls+pix --fusions none single cls cls+pix --no_boundary --flip"
CKS=""
for r in A0_baseline_s0 A1_clshead_s0 A3_sizeweight_s0 A4_boundaryweight_s0 A5_clshead_sizeweight_s0; do
  CK=checkpoints/$r/best_single_mIoU.pth; [ -f $CK ] || continue
  CKS="$CKS $CK"
  [ -n "$EXT" ] && { $PY -m src.evaluation.evaluate --ckpt $CK --ext_cls $EXT $F > logs/p3_${r}_extcls.log 2>&1 || echo "FAILED p3 $r"; }
done
$PY -m src.evaluation.evaluate --ckpt $CKS $F > logs/p3_ensemble.log 2>&1 || echo "FAILED ensemble"
[ -n "$EXT" ] && { $PY -m src.evaluation.evaluate --ckpt $CKS --ext_cls $EXT $F > logs/p3_ensemble_extcls.log 2>&1 || echo "FAILED ensemble ext"; }
[ -n "$EXT" ] && { $PY -m src.evaluation.evaluate --ckpt $CKS --ext_cls $EXT $F --scales 0.5 0.75 1.0 1.25 1.5 1.75 > logs/p3_ensemble_extcls_ms.log 2>&1 || echo "FAILED ensemble ext ms"; }
echo "=== $(date) phase3 done"
