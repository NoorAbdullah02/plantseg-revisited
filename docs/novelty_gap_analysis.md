# Novelty and gap analysis — how to make this paper stronger (2026-12-06)

Companion to `docs/gap_analysis.md` (gaps in *prior* work) and `docs/novelty_search.md` (what is *not* new).
This document is the reverse view: what a Q1 reviewer at *Computers and Electronics in Agriculture* is likely to
attack in **our** paper, what novelty is defensible today, and which additions buy the most credibility per GPU-hour.
Every number quoted here is measured (test split, locked predictions) and reproducible with the commands given.

---

## 0. What changed in this pass (added, measured, in the paper)

Two new analyses were added to the paper. Neither needed new inference or a second look at the test images: both are
post-hoc computations on the saved confusion matrices (`results/final/test/*/confusion.npy`) and per-image records
(`per_image.csv`) of the single locked test evaluation.

Script: `python scripts/analysis_ceiling_taxonomy.py`
Outputs: `results/tables/analysis_ceiling_taxonomy.csv`, `analysis_ceiling_taxonomy_seeds.csv`,
`table_identity_ceiling.md`, `results/figures/paper/fig_identity_ceiling.{png,pdf}`.
Paper: new Section "How much of the remaining error is naming?" with a table and a figure.

| Analysis | What it measures | Baseline (3 seeds, TTA) | Proposed (3 seeds, TTA) |
|---|---|---:|---:|
| Official 116-class metric | as evaluated | 46.23 mIoU / 60.20 mAcc | 48.42 / 62.63 |
| Host-merged labels (116 → 71) | cost of attributing a disease to the right host | 51.72 / 65.88 | 52.46 / 66.95 |
| Identity ceiling | score of the model's *own* lesion mask with perfect image-level naming | 64.28 / 77.80 | 64.69 / 78.59 |

Three consequences, all new to the paper:

1. **Host attribution is 5.5 mIoU of the error** (baseline) and 4.0 mIoU for the proposed model, i.e. 1.45 of the
   2.19-point gain sits in labels that differ only in host. This converts the qualitative "same pathogen, different
   host" finding in the confusion analysis into a quantified share of the metric.
2. **The ceiling of these masks is ~64.3–64.7 mIoU**, so naming is worth ~18 mIoU for the baseline and ~16 for the
   proposed model, and the mask itself caps the final score at about 64 mIoU no matter how good naming gets.
3. **The +2.19 mIoU gain decomposes exactly** into +0.41 from better masks (the ceiling rises) and +1.78 from better
   naming (the distance to the ceiling falls), consistent with the independent 79.4 %→82.2 % identity / 70.6 %→70.8 %
   lesion-IoU split already in the paper. It also says plainly that the method removes roughly a tenth of the naming
   gap, which is the honest size of the contribution and pre-empts an obvious reviewer objection.

Reconstruction is validated inside the script: per-image and confusion-based recomputation reproduces the stored
`metrics.json` mIoU/mAcc to within 0.05 points for every run (the script warns instead of silently continuing).

---

## 1. Reviewer-lens gap audit of our own paper

Severity: **H** = likely to block or trigger major revision, **M** = reviewer will ask, **L** = polish.

| # | Gap in *our* paper | Sev. | Status / cheapest fix |
|---|---|---|---|
| R1 | Headline mIoU gain depends on TTA; without TTA only mAcc is significant | H | Already reported honestly (bootstrap table). The new decomposition holds without TTA too: +0.55 mIoU of naming gain against +0.10 of mask gain (three-seed means, no TTA). **Done** |
| R2 | "Error is mostly identity" was supported by two summary numbers only | H | Now backed by an exact oracle bound and a label-merge experiment. **Done** |
| R3 | Component novelty is thin (EncNet-style head + rule) — reviewers may call it incremental | H | Cannot be fixed by wording. Needs one genuinely new, validated component (see §3, P1). Mitigation today: the paper's own novelty note + the audit/protocol contribution carries the paper |
| R4 | Single dataset for the main claim; cross-dataset is binary only | M | State as scope, which the paper does; the honest option is one more multiclass source, which does not exist publicly (see §4) |
| R5 | Efficiency: 235 M params / 786 GFLOPs / 659 ms with TTA; no edge deployment | M | Practitioners in this journal care. Add a latency/accuracy table at a mobile operating point (P2-#4) or an explicit "not deployable as-is" statement (present) |
| R6 | 3 seeds, one GPU, no variance for the leaderboard rows | M | Cheap to extend to 5 seeds for A0/A1 only (P2-#3) |
| R7 | No healthy/open-set behaviour; prior assumes one disease per image | M | Quantify the risk rather than argue it (P1-#2) — a healthy-leaf false-positive rate is the single most requested number for a field-deployment claim |
| R8 | Only synthetic corruptions; real field images are not degraded synthetically | L | Already caveated; a small real-world subset (e.g. night/low-light field photos) would be additive, not necessary |
| R9 | Audit findings (validation-on-test, duplicates) may be contested by the original authors | M | Keep the protocol framing ("what the shipped config would do if run as published"), not the accusation framing. Present wording is careful; do not strengthen it |
| R10 | Reproducibility: 57 GB checkpoints, chain scripts, no released model weights | L | Release `best_*.pth` for A0/A1 (2 × ~2.7 GB) with the code; reviewers increasingly ask |

---

## 2. Novelty audit — what we may and may not claim

| Component | Closest prior work | Verdict | Claim allowed |
|---|---|---|---|
| Image-level disease head (single-label softmax on pooled backbone features) | EncNet SE-loss (Zhang et al. 2018); presence losses (2018); joint seg+cls plant-disease work | **Not novel** as a component | "Adaptation of EncNet's presence branch to the single-label case PlantSeg requires" |
| Inference-time single-disease relabelling | No exact prior found; a direct consequence of a dataset property we verified | **Modest, dataset-specific** | "Exploiting a verified dataset property", with the assumption stated |
| Lesion-size weights | Shirokikh et al. 2020 (inverse-volume); blob loss | **Not novel**, negative-to-neutral here | "Transfer of an existing idea, no gain when combined" |
| Boundary weights / logit adjustment | Standard (U-Net weight maps; Menon et al. 2021) | **Not novel**, negative here | Report as negative results |
| Benchmark audit (validation-on-test, 230/1561 duplicates, EXIF misalignment) | No prior PlantSeg paper checks any of this | **New for this benchmark** | Primary contribution — keep |
| Leakage-free protocol + corrected leaderboard (SegFormer 26.28 → 40.22) | Protocols exist generally; nobody applied/measured on PlantSeg | **New for this benchmark, high practical value** | Second contribution — keep |
| Identity-ceiling + host-merged taxonomy analysis (new today) | Oracle analyses exist in medical seg; label-merging evaluation is used in taxonomy-aware benchmarks; not reported for PlantSeg | **New for PlantSeg, and it is a transferable evaluation recipe** | "We propose an exact ceiling/decomposition for single-label-per-image segmentation benchmarks" — this is the strongest *methodological* novelty in the paper now |

Net: the defensible novelty of this paper is **benchmark + protocol + measurement methodology**, not architecture.
That is a legitimate Q1 story for this journal, and the added analysis makes the "identity dominates" claim
measurable rather than rhetorical. Do not re-word the head as a new architecture.

---

## 3. Where the next novelty should come from (ranked by payoff per GPU-hour)

Costs assume the existing recipe on the RTX 5070 (12 GB), ~9–11 h per 40k-iteration run, ~14 min per TTA test pass.

### P1 — Host-aware hierarchical decoding (highest payoff; the paper's own error analysis points here)

**Status (2026-12-06): implemented, unit-tested and smoke-tested; not yet trained.** Code in
`src/datasets/taxonomy.py`, heads in `src/models/segmentor.py`, decode in `src/evaluation/inference.py`, configs
`configs/full/A6_hierarchical*.yaml`, tests in `tests/test_taxonomy.py`; pre-declared rule, success criteria and the
exact commands are in `docs/P1_hierarchical_plan.md`. Remaining cost: 3 × ~12 GPU-hours + one locked test pass.
- **Idea**: replace the flat 115-way head with two coupled heads, `disease name` (71 classes) and `host` (34), and
  decode *jointly*: score each legal `(host, disease)` pair as `log p(name) + log p(host) + log p(pair | name, host)`
  from the segmentation evidence; the single-disease rule then assigns that pair's flat class id to all lesion pixels.
  A legality mask (which pairs exist in the taxonomy) makes illegal combinations impossible.
- **Why it is defensible**: the new Table X shows 5.5 mIoU is spent on host attribution and 1.45 of our gain already
  comes from host labels. This component targets exactly that quantity, and the flat benchmark metric still applies
  (the hierarchical head is decoded back to a flat class), so comparability is preserved — unlike a label-space change.
- **Novelty risk**: hierarchical/multi-task classification is well known; the claim is "hierarchy-consistent decoding
  for single-disease plant segmentation", plus the measurement that shows why it should work. Medium.
- **Cost**: 1 training run (add 2 linear heads, ~0 extra FLOPs) + 1 test pass. ~12 GPU-hours (implemented; see the status note above).
- **Expected**: +1.5 to +3 mIoU, mostly in the 45 host-ambiguous classes; a *negative* result is also informative and
  cheap to report.

### P2 — Open-set / healthy-leaf false-positive evaluation (highest reviewer payoff per hour)
- **Idea**: run both models zero-shot on healthy leaf images (PlantVillage "healthy" classes, CC-BY, ~20–25 crops;
  check licensing before use) and report: mean predicted lesion area, fraction of healthy images with >1 % predicted
  lesion, and an abstention curve using the image-level head's max softmax probability.
- **Why it matters**: the prior assumes one disease per image and PlantSeg has no healthy images. Without this number
  the paper cannot say anything about deployment on asymptomatic plants, which is the first question a field reader asks.
- **Cost**: ~1–2 h GPU (inference only) + data download/verification. No training.
- **Novelty**: none of P1–P4 report it; it is a measurement, not a method. Report as a limitation-quantifying study.

### P3 — Ensemble distillation to a single 48 ms model
- **Idea**: distil the val-selected 5-model ensemble (49.19 mIoU, 2.5 s/img) into one A1 student with KL on the fused
  probability plus the hard label; keeps the single-disease rule.
- **Why**: closes the gap between the 48.76 single model and the 49.19 ensemble at single-model latency — a clean
  "accuracy per millisecond" win the journal's applied readership values.
- **Cost**: 1 training run + 1 test pass (~12 GPU-hours). Needs ensemble probabilities saved (currently not cached:
  one extra inference pass over train+test is required to produce soft targets).
- **Novelty**: distillation is standard; the claim is practical (deployment point), not methodological.

### P4 — Calibration and selective prediction
- **Idea**: reliability diagram + ECE for the image-level head and for the fused disease decision; risk–coverage curve
  (abstain when head confidence is low → route to a human). Report accuracy at 80/90/95 % coverage.
- **Why**: "when should the system say it does not know" is a decision-support question, well matched to this journal;
  it needs no new training, only logits per image (one inference pass, ~40 min for both models).
- **Novelty**: low as a method (standard selective prediction), high as an application result for this benchmark.

### P5 — Severity grading as downstream utility
- **Idea**: from the predicted mask, area fraction → severity bin; measure agreement with the ground-truth-mask bin
  (±1 bin accuracy, weighted κ) and whether the proposed model improves severity decisions more than IoU suggests.
- **Why**: severity, not class maps, is what drives treatment decisions; it makes the paper's practical value explicit
  without touching the benchmark metric.
- **Cost**: inference only (~1 h) if predicted masks are re-generated and stored.
- **Novelty**: new task framing on PlantSeg; easy to add as a table.

### P6 — Five seeds for the two main rows
- **Cost**: 2 extra runs per family ≈ 40 GPU-hours; pure statistics, no novelty.
- **When**: only if the venue's reviewers ask, or if the remaining time budget is large. Three seeds already give CIs
  that exclude zero for both metrics with TTA.

### Not recommended for this submission
- **Multiclass cross-dataset transfer**: no public dataset shares the 115-class taxonomy; building one is a separate
  paper (and the paper already says so).
- **Instance-level (touching-lesion) segmentation**: a different task and annotation; P1–P3 already flag it as open.
- **A new backbone / NAS sweep**: expensive, and the paper's point is the protocol and the prior, not the encoder.

---

## 4. Gap table — prior work vs us, after this pass

Updated from `docs/gap_analysis.md`; only rows that changed are shown.

| Gap | Before | Now |
|---|---|---|
| G8 per-class / rare-class analysis | tertiles + per-class deltas | unchanged, plus host-merged per-class view (new Table X) |
| G13 fine-grained / host confusion | qualitative ("same pathogen, different host") | **quantified**: 5.5 mIoU host-attribution tax in the baseline, 4.0 in ours |
| G12 explainability + error decomposition | identity vs localisation summary numbers | **exact decomposition**: +0.41 masks / +1.78 naming of the +2.19 gain, with an oracle ceiling of ~64 mIoU |
| G16 edge efficiency | not measured (659 ms with TTA) | still open; P3/P5 add deployment-relevant numbers but not an edge benchmark |
| G17 healthy / open-set | not measurable (no healthy images in v7) | still open; P2 is the concrete, cheap fix |

---

## 4b. What each run actually buys you (what to expect from Part B steps)

Every row is a measured quantity, not a hope. "Claim allowed" is the strongest sentence that row can support.

| Run (Part B step) | Measured quantity | What you gain | Claim allowed / gap addressed |
|---|---|---|---|
| A6 three seeds, val only (1) | val mIoU/mAcc of the hierarchical model, 3 seeds, and the val ranking | a second, independent architecture variant with the same statistics as A1 | none yet (val is not evidence); decides whether the rest of the budget is spent |
| A6 val sweeps (2) | whether `hier` or `hier+pix` wins, and whether TTA is needed | tells you if the pixel evidence adds anything beyond the two heads | none yet; fixes the single inference setting for the locked test |
| Locked test, once (4) | test mIoU/mAcc, duplicate-free score, host-merged mIoU, identity ceiling | **the decision**: does hierarchical decoding improve the official benchmark? | if both metrics improve: "hierarchy-consistent decoding of a verified taxonomy improves single-disease plant segmentation" (component contribution, G13 partially closed, G14 extended). If not: "decomposing the image-level prior into name x host does not help on PlantSeg", a negative result that saves the next group 27 GPU-h (G13 stays open, now bounded) |
| Same run, per-class table | mIoU on the 45 host-ambiguous classes vs the 70 others | where the mechanism acts, or fails to | "the gain is concentrated in host-ambiguous classes" (supports the mechanism) or "no concentration" (kills it) — either way a real finding |
| Host-merged recompute (4) | host tax: 4.04 mIoU for A1 today | how much host attribution remains after a host-aware head | the first measured number for "how much of the host tax is learnable", not just measurable |
| Legality-mask control (5) | how often the unmasked argmax lands on an impossible pair; ΔmIoU | separates the decomposition from the constraint | either "the taxonomy constraint is worth X mIoU" (a new, transferable trick for any dataset with a product label space) or "the constraint never binds; the decomposition is the whole story" |
| Loss-split sensitivity (6) | val mIoU/mAcc at 0.20/0.20 vs 0.25/0.15 | robustness of the design choice | "the result is not sensitive to the two loss weights" |
| Healthy-leaf study (7) | predicted lesion area on asymptomatic leaves, false-positive rate, abstention curve | the paper's biggest stated limitation becomes a number | new gap G17 measured for PlantSeg for the first time: nobody has reported false-positive behaviour on healthy plants |
| Calibration (8) | ECE, reliability diagram, accuracy at 80/90/95 % coverage | a deployment-relevant claim | "the model can be made to abstain, at a quantified accuracy cost" (selective prediction on a segmentation benchmark) |
| Severity grading (9) | ±1-bin agreement, weighted kappa of lesion-area severity | downstream utility beyond IoU | "the segmentation error that remains does/does not change the severity decision" |
| Distillation (10) | single-model mIoU vs the 49.19 ensemble at 48 ms | a deployable operating point | "ensemble accuracy at single-model latency" (practical, not methodological) |
| 5 seeds (10) | tighter CIs for A0/A1/A6 | statistics only | nothing new scientifically; only answer if a reviewer asks |

Hard limits, so the expectations stay honest: none of these runs produces a new architecture, a multiclass cross-dataset
benchmark (no such dataset exists publicly), instance-level (touching-lesion) segmentation, or an edge-device benchmark.
Those stay as stated future work.

## 5. Recommended order of work

1. **Submit-ready now**: the paper stands on audit + protocol + corrected leaderboard + single-disease prior +
   the new ceiling/taxonomy analysis. Fill the remaining `[TODO]` fields (emails, affiliation, CRediT, repository),
   release audit lists and A0/A1 weights.
2. **+12 GPU-hours, one night**: P1 (hierarchical host decoding). It is the only addition that could turn an
   incremental-component objection into a component contribution, and it targets the quantity Table X now measures.
3. **+2 GPU-hours**: P2 (healthy-leaf false positives) and P4 (risk–coverage). Both are inference-only and answer the
   two most predictable reviewer questions for a field-deployment paper.
4. **Optional**: P3 (distillation) and P5 (severity) if the venue pushes on practical value; P6 only on request.

## 6. What not to claim

- Do not call the image-level head a new architecture; do not rename the model (the "SFA-PlantSeg" name stays unused).
- Do not present the host-merged metric as a replacement for the official metric — it is a diagnostic, reported next to
  the official number, never instead of it.
- Do not quote the identity ceiling as an achievable score; it is a bound computed with ground-truth labels.
- Do not extend the audit's "validation-on-test" finding into a claim about how the published 46.24 was produced.
