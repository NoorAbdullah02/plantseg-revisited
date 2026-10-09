# PlantSeg v7 — multiclass segmentation study (work in progress)

Environment: `conda activate plantseg-q1` (pinned in `requirements.lock.txt`, `environment.yml`). Raw data: `/Research/PlantSeg/dataset` (unchanged).

| Step | Command |
|---|---|
| Dataset audit | `python scripts/audit_dataset.py && python scripts/audit_report.py` |
| Unit tests | `python -m pytest -q` |
| Train one config | `python -m src.trainers.train --config configs/full/A0_baseline.yaml [--resume]` |
| Val evaluation (+TTA) | `scripts/post_eval.sh A0_baseline_s0` |
| Final test (once per final model) | `python -m src.evaluation.evaluate --ckpt <ckpt> --split test --fusion single --i_confirm_final_test` |
| Robustness | add `--corruption <name> --severity 1..5` to the evaluate command |
| Paired bootstrap | `python scripts/bootstrap_compare.py results/eval/A results/eval/B` |
| Seg-Grad-CAM figure | `python -m src.visualization.explain --ckpt <ckpt> --split val --out results/figures/explain/x` |

## Resume (state at 2026-10-09 09:27)
Done: audit, pilots, A0. Stopped: A1 (resumes from iter 2000). Remaining queue, run from this folder:
```
scripts/run_queue.sh configs/full/A1_clshead.yaml configs/full/A2_logitadj.yaml
scripts/post_eval.sh A0_baseline_s0 A1_clshead_s0 A2_logitadj_s0
scripts/run_queue.sh configs/full/A3_sizeweight.yaml configs/full/A4_boundaryweight.yaml
scripts/post_eval.sh A3_sizeweight_s0 A4_boundaryweight_s0
```
Status and decisions: `docs/research_log.md`; plan: `docs/research_plan.md`; audit: `results/audit/dataset_audit.md`.
