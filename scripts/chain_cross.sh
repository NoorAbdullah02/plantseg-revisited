#!/usr/bin/env bash
# After the locked final stage: zero-shot binary cross-dataset evaluation on RiceSeg-5932 (secondary task).
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sleep 60
while pgrep -f "^bash scripts/chain_(final|master4|phase3).sh" > /dev/null; do sleep 120; done
[ -f results/final/plan.json ] || { echo "no final plan"; exit 1; }
for name in A0_baseline_s0 A1_clshead_s0 A5_clshead_sizeweight_s0; do
  CK=$($PY -c "import json,sys;p=json.load(open('results/final/plan.json'));r=[x['ckpt'] for x in p['test_runs']+p['ablation_runs'] if x['run']=='$name'];print(r[0] if r else '')")
  [ -n "$CK" ] || continue
  for i in 1 2 3; do $PY -m src.evaluation.cross_dataset --ckpt $CK --dataset riceseg --flip --out results/final/cross/riceseg_$name > logs/cross_$name.log 2>&1 && break; sleep 30; done; [ -f results/final/cross/riceseg_$name/metrics.json ] || echo "FAILED cross $name"
done
git add -A && git commit -qm "Cross-dataset (RiceSeg-5932, binary, zero-shot) results

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
echo "=== $(date) cross done"
