#!/usr/bin/env bash
# Last unattended step: paper figures + generalization/explainability analyses + test failure gallery.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sleep 90
while pgrep -f "^bash scripts/chain_(cross|final|master4|phase3).sh" > /dev/null; do sleep 120; done
[ -f results/final/plan.json ] || { echo "no final results"; exit 1; }
MAIN=$(ls -d results/final/test/A1_clshead_s0_tta 2>/dev/null | head -1)
$PY scripts/make_figures.py > logs/make_figures.log 2>&1 || echo "FAILED figures"
$PY scripts/arch_diagram.py > /dev/null 2>&1 || echo "FAILED arch"
if [ -n "$MAIN" ]; then
  CK=$($PY -c "import json;p=json.load(open('results/final/plan.json'));print([r['ckpt'] for r in p['test_runs'] if r['run']=='A1_clshead_s0'][0])")
  WORST=$($PY -c "import pandas as pd;d=pd.read_csv('$MAIN/per_image.csv');print(' '.join(d.sort_values('fg_iou').stem.head(6)))")
  BEST=$($PY -c "import pandas as pd;d=pd.read_csv('$MAIN/per_image.csv');d=d[d.gt_class==d.pred_major_class];print(' '.join(d.sort_values('fg_iou').stem.tail(4)))")
  for i in 1 2 3; do $PY -m src.visualization.explain --ckpt $CK --split test --stems $WORST --fusion single --out results/figures/explain/A1_test_failure_cases > logs/explain_fail.log 2>&1 && break; sleep 30; done
  for i in 1 2 3; do $PY -m src.visualization.explain --ckpt $CK --split test --stems $BEST --fusion single --out results/figures/explain/A1_test_success_cases > logs/explain_success.log 2>&1 && break; sleep 30; done
fi
$PY scripts/make_tables.py > logs/make_tables.log 2>&1 || echo "FAILED tables"
git add -A && git commit -qm "Paper figures, generalization/explainability analyses, failure gallery

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
echo "=== $(date) ALL DONE"
