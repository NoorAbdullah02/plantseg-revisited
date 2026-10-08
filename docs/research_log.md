# Research log

## 2026-10-08
- Stage 1 audit complete (results/audit/dataset_audit.md).
- Stage 2 code + 17 unit tests passing; overfit sanity test passed.
- Phase C pilots launched 13:30 (4 backbones, 8k iters, batch 8, identical recipe, val only).
- **Pre-declared backbone selection rule** (written before any pilot validation result existed):
  score = (val mIoU + val mAcc)/2 at the final pilot iteration, fusion 'none'; ties < 0.1 pt -> fewer params.
  Implemented in scripts/select_backbone.py; full runs A0 (baseline), A1 (image-level head, H1), A2 (logit adjustment, H2)
  start automatically after the pilots (scripts/auto_pipeline.sh).
