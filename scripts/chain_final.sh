#!/usr/bin/env bash
# LOCKED FINAL STAGE (runs once, unattended): selection from VAL -> committed plan -> test evals -> stats -> robustness -> figures.
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { for i in 1 2 3; do "$@" && return 0; echo "RETRY $i: $*" | cut -c1-200; sleep 30; done; return 1; }
sleep 30
while pgrep -f "bash scripts/chain_(master4|phase3).sh" > /dev/null; do sleep 120; done
[ -f results/final/plan.json ] && { echo "final plan already exists; refusing to re-run the locked test stage"; exit 1; }
$PY scripts/select_final.py > results/tables/val_ranking.txt 2>&1
$PY scripts/final_plan.py > logs/final_plan.log 2>&1 || { echo "plan failed"; exit 1; }
echo "- $(date '+%F %T') Final plan fixed from VAL before any test evaluation: results/final/plan.json" >> docs/research_log.md
git add -A && git commit -qm "Final test plan fixed from val ranking (before test evaluation)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
bash results/final/test_commands.sh
SEL=$($PY -c "import json;p=json.load(open('results/final/plan.json'));print([r['run'] for r in p['test_runs'] if r['run'].startswith('A1_clshead_s0')][0])")
for m in tta plain; do
  $PY scripts/bootstrap_compare.py results/final/test/A0_baseline_s0_$m results/final/test/${SEL}_$m --n 2000 --out results/statistics/test_A0_vs_A1_$m.json > /dev/null 2>&1 || echo "FAILED bootstrap $m"
done
for name in A0_baseline_s0 $SEL; do
  CK=$($PY -c "import json;p=json.load(open('results/final/plan.json'));print([r['ckpt'] for r in p['test_runs'] if r['run']=='$name'][0])")
  for c in gaussian_blur motion_blur jpeg gaussian_noise low_light shadow occlusion downscale; do
    for s in 1 3 5; do
      retry $PY -m src.evaluation.evaluate --split test --i_confirm_final_test --ckpt $CK --fusion single --flip --no_boundary --corruption $c --severity $s --out results/final/robust/${name}__${c}${s} > /dev/null 2>&1 || echo "FAILED robust $name $c $s"
    done
  done
done
CK=$($PY -c "import json;p=json.load(open('results/final/plan.json'));print([r['ckpt'] for r in p['test_runs'] if r['run']=='$SEL'][0])")
retry $PY -m src.visualization.explain --ckpt $CK --split val --n 8 --fusion single --out results/figures/explain/A1_val_examples > logs/explain.log 2>&1 || echo "FAILED explain"
$PY scripts/summarize_final.py > results/tables/final_summary.txt 2>&1 || echo "FAILED summarize"
git add -A && git commit -qm "Locked test results, statistics, robustness, explainability

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
echo "=== $(date) FINAL done"
