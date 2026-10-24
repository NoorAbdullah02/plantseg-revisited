#!/usr/bin/env bash
# Corrected leaderboard (after the locked final stage): train B1-B3 -> val sweeps -> ONE test eval per model
# (checkpoint chosen on val by the same rule; plain + official TTA).
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
sleep 120
while pgrep -f "^bash scripts/chain_(final|cross|figs|master4).sh" > /dev/null; do sleep 120; done
scripts/run_queue_retry2.sh configs/bench/B2_convnext_base.yaml configs/bench/B3_convnext_base_clshead.yaml configs/bench/B1_segformer_b5.yaml
for r in B2_convnext_base_s0 B3_convnext_base_clshead_s0 B1_segformer_b5_s0; do
  [ -f experiments/$r/summary.json ] || continue
  for c in best_single_mIoU best_single_mAcc; do scripts/quick_val_tta.sh checkpoints/$r/$c.pth; done
  CK=$($PY - <<PYEOF
import json,glob
best=None
for d in glob.glob("results/eval/${r}__*__val__single_flip_ms"):
    m=json.load(open(d+"/metrics.json")); s=(m["mIoU"]+m["mAcc"])/2
    if best is None or s>best[0]: best=(s,m["ckpt"])
print(best[1] if best else "")
PYEOF
)
  [ -n "$CK" ] || { echo "no val result $r"; continue; }
  echo "- $(date '+%F %T') bench $r: test checkpoint chosen on val = $CK" >> docs/research_log.md
  for tag in plain tta; do
    A="--fusions none single --no_boundary"; [ $tag = tta ] && A="$A --flip --scales 0.5 0.75 1.0 1.25 1.5 1.75"
    for i in 1 2 3; do $PY -m src.evaluation.evaluate --split test --i_confirm_final_test --ckpt $CK --fusion single $A --out results/final/test/${r}_$tag > logs/test_${r}_$tag.log 2>&1 && break; sleep 30; done
  done
done
$PY scripts/summarize_final.py > results/tables/final_summary.txt 2>&1
$PY scripts/make_tables.py > /dev/null 2>&1
git add -A && git commit -qm "Corrected leaderboard: SegFormer-B5, ConvNeXt-B, ConvNeXt-B+head under the leakage-free protocol

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
echo "=== $(date) bench done"
