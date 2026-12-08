# P1 — Host-aware hierarchical decoding: implementation and pre-declared rule (2026-12-06)

Status: **implemented, unit-tested, smoke-tested; not yet trained.** No test-split evaluation has been run for this
model, and the locked test results of the paper are untouched.

Motivation (from `docs/novelty_gap_analysis.md` and the paper's new Section 7.2): merging the 116 labels into 71 by
stripping the host costs the baseline 5.5 mIoU and the proposed model 4.0 mIoU, and 1.45 of the 2.19-point gain sits
in labels that differ only in host. P1 targets exactly that quantity without leaving the official 116-class label
space, so the benchmark number stays comparable.

## 1. What was built

| Piece | File | Notes |
|---|---|---|
| Taxonomy (single source of truth) | `src/datasets/taxonomy.py` | 115 disease classes → **70 disease names** × **34 hosts**; `pair_to_flat` table; **legality mask** (115 legal pairs); `decode_hier()` |
| Heads | `src/models/segmentor.py` (`hier_head=True`) | LayerNorm→Dropout→Linear on the pooled last-stage features: `name` (71 logits) and `host` (34 logits); the flat 115-way head stays **off** in A6 so the only change against A1 is the image-level decomposition |
| Loss | `src/losses/losses.py` (`name_w`, `host_w`) | plain CE with label smoothing 0.1 on both heads; targets derived from the existing image disease id, so **no new annotation** |
| Decoding | `src/evaluation/inference.py` | new fusion modes `hier` and `hier+pix`: score = log p(name) + log p(host) (+ log pixel evidence for `hier+pix`) over legal pairs only, then map the winning (name, host) pair back to its flat class id and relabel all lesion pixels with it |
| Configs | `configs/full/A6_hierarchical{,_seed1,_seed2}.yaml` | identical recipe to A1: ConvNeXt-L IN-22k, 40k iters, batch 4 × accum 2, same schedule, same augmentation; `name_w=0.25`, `host_w=0.15` so the image-level loss budget is **0.4, unchanged from A1's `cls_w`** |
| Val fusions | same configs | `[none, single, hier, hier+pix]` — evaluated at every val interval, exactly like A1's `[none, single, cls, cls+pix]` |
| Tests | `tests/test_taxonomy.py` (7 new tests; suite 30/30) | taxonomy partition, legality (an impossible (name, host) pair can never be decoded, even with high probability), pixel-evidence decoding, head shapes + loss backward, fusion relabelling, flat-vs-hier image prediction |

Sanity checks run: `python -m pytest -q` → 30 passed; a 4-iteration smoke run of the A6 config on a tiny backbone
(`--smoke`, CPU-scale crop) showed the loss is `ce + 0.4·aux + name + host`, and a full val pass produced all four
fusion outputs; `src/evaluation/evaluate.py --fusion hier --fusions none single hier hier+pix` ran end-to-end and wrote
`metrics.json` with a `fusion_summary` containing every mode. The smoke artifacts were deleted afterwards.

## 2. Pre-declared rule (written before any A6 result exists)

Unchanged from the paper's protocol, and restated here so it cannot be adjusted later:

1. **Model/config selection uses the validation split only**, with the rule already used for every other run:
   `score = (val mIoU + val mAcc) / 2`, maximised over all val-evaluated A6 configurations (checkpoint × fusion ×
   TTA on/off). Ties below 0.1 point go to the simpler setting (no TTA).
2. **The test split is evaluated once** per selected A6 model, through the same locked script
   (`src/evaluation/evaluate.py --split test --i_confirm_final_test`), after `scripts/select_final.py` and
   `scripts/final_plan.py` have ranked the val rows. `scripts/final_plan.py` now knows about the `hier`/`hier+pix`
   fusions and only offers them to runs that have the heads.
3. **Primary comparison**: A6 (hier) against A1 (flat `cls` head) under the *same* inference setting and the same
   three seeds, on the official 116-class metric, plus the duplicate-free test score. A6 wins only if it improves
   **both** mIoU and mAcc, which is the criterion the paper already applies to A1.
4. **Negative result commitment**: if A6 does not beat A1 by both metrics on the locked test set, the paper keeps A1
   as the proposed model and A6 is reported as a negative ablation ("hierarchical decoding did not improve on the flat
   image head"), not quietly dropped. This is the same treatment A2/A4/A5 already received.
5. **Secondary, pre-specified measurements** (all from the same single test pass, using
   `scripts/analysis_ceiling_taxonomy.py`): host-merged mIoU (the tax should fall below A1's 4.04 if the host head is
   doing its job), identity ceiling, and the mIoU restricted to the 45 host-ambiguous classes. Only these are looked
   at; no new metric is invented after seeing the result.

## 3. Exact commands

```bash
# 1. three seeds, same recipe as A1 (measured on this machine: ~9 h per seed)
python -m src.trainers.train --config configs/full/A6_hierarchical.yaml
python -m src.trainers.train --config configs/full/A6_hierarchical_seed1.yaml
python -m src.trainers.train --config configs/full/A6_hierarchical_seed2.yaml

# 2. val sweeps (single scale, flip, official multi-scale TTA) for every run, as for A1
scripts/post_eval.sh A6_hierarchical_s0     # and the two seed runs

# 3. rank on VAL only, then regenerate the (now pre-declared) test plan
python scripts/select_final.py && python scripts/final_plan.py

# 4. the locked test evaluation, once, for the val-selected A6 setting
bash results/final/test_commands.sh     # A6 entries use --fusion hier|hier+pix and --fusions none single hier hier+pix

# 5. the two analyses that P1 is supposed to move
python scripts/analysis_ceiling_taxonomy.py
```

## 4. What would count as success

| Quantity | A1 today (3 seeds, TTA) | P1 target | Why |
|---|---:|---|---|
| mIoU / mAcc (official) | 48.42 / 62.63 | > 48.42 **and** > 62.63 | the paper's criterion for any proposed model |
| host-merged tax (mIoU) | 4.04 | < 4.04 | the host head should place ambiguous classes correctly |
| mIoU on the 45 host-ambiguous classes | reported by per-class table | higher than A1's | where the mechanism acts |
| identity ceiling | 64.69 | roughly unchanged | P1 changes naming, not masks — if the ceiling moves a lot, something else changed |

Expected honest outcome: +0.5 to +2 mIoU overall, concentrated in the host-ambiguous classes, with a visibly smaller
host tax. If the gain is only in the merged-label view and not in the official metric, that is still informative and is
reported as a partial result.

## 5. Cost and risks

- ~9 GPU-hours per seed measured on the A1 runs of this machine (3 seeds ≈ 27 GPU-hours; the plan's earlier 12 h
  estimate was conservative), no extra inference cost: the two heads add 70 + 34 = 104 output
  units to a 235 M-parameter model, and inference latency is unchanged (the extra heads run once per image).
- Risk 1: the host head may be easy (34-way, strong visual cue) and add little beyond what the flat head already
  encodes. Mitigation: the secondary measurements above say *why* it did or did not help.
- Risk 2: 44 of 115 classes are host-ambiguous but host-ambiguous classes are also rare, so the absolute gain may be
  small. This is a reporting issue, not a validity issue.
- Risk 3: two heads on the same pooled feature may compete with the segmentation gradient. The 0.4 image-level budget
  is unchanged from A1 so the comparison stays fair; if `name`+`host` loss fails to converge, lower `host_w` first.
