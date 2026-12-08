# Research-gap analysis of prior PlantSeg work (2026-10-25)

Sources read (full text via PMC/Frontiers; summaries checked against the text):
- **[P1]** Wei et al., *A Large-Scale In-the-wild Dataset for Plant Disease Segmentation*, Scientific Data 2026 (PMC12891534).
- **[P2]** STAR-Net, Front. Plant Sci. 2026, doi:10.3389/fpls.2025.1706072 (PMC12891118).
- **[P3]** PlantFormer, Front. Plant Sci. 2026, doi:10.3389/fpls.2026.1853571 (PMC13350167).
- **[P4]** Lightweight YOLOv11m-seg instance segmentation on PlantSeg, Front. Artif. Intell. 2026, doi:10.3389/frai.2026.1835997
  (instance task, oracle crops; explicitly not comparable to semantic mIoU; mentions a SegNeXt 53.89% figure from an
  unidentified source — to be traced before citing).

## A. Gaps found in each prior paper

| Gap | P1 | P2 | P3 | P4 | Evidence in the papers |
|---|:-:|:-:|:-:|:-:|---|
| G1 Model selection protocol unclear / test used for selection | ✗ | ✗ | ✓ (held-out test) | ✗ (criterion not recorded) | P1: "does not say whether validation was used for model selection"; official code validates on test (our audit) |
| G2 Data leakage / duplicates not checked | ✗ | ✗ | ✗ | ✗ | none of the papers mention duplicates; we found 230/1,561 test images duplicated in train/val |
| G3 Dataset version / split inconsistent | ✗ (paper split ≠ released split) | ✗ ("11,400+", 80/10/10, test of 2,294) | ✗ ("11,400+", 80/20) | ~ (9,166/1,146/1,146) | four different splits for "PlantSeg" → numbers not comparable |
| G4 No seeds / variance for main comparison | ✗ | ~ (3 seeds proposed model only; baselines 1 run) | ~ (seeds for ablations only) | ✗ (single seed) | |
| G5 Baselines copied, not re-trained under the same protocol | – | unclear | ✗ (SegNeXt copied) | ✗ | P3 Table 5 note "reported from the published benchmark" |
| G6 Confounded comparisons (loss + architecture changed together) | – | ✗ (DPW-Loss only for STAR-Net) | ~ | ✗ (oracle crops) | |
| G7 mIoU and mAcc not improved together | ✗ (ConvNeXt-L vs SegNeXt trade-off) | ✗ (mAcc 52.67 < SegFormer 55.24) | ✓ | ✗ | |
| G8 No per-class / rare-class quantitative analysis | ✗ (counts only) | ✗ ("narrative only") | ✗ | ✗ | all papers name long-tail as the main problem |
| G9 No size-stratified (small-lesion) metrics | ~ (scatter vs mask ratio) | ✗ | ✗ | ✗ | all name small/dense lesions as a key failure |
| G10 No controlled robustness tests | ✗ | ✗ (claimed, not measured) | ✗ | ✗ | |
| G11 No cross-dataset generalisation | ✗ | ✗ | ✗ | ✗ | |
| G12 Explainability only qualitative or absent | ✗ | ~ (qualitative Grad-CAM) | ~ (qualitative Grad-CAM) | ✗ | |
| G13 Fine-grained confusion between similar diseases | named, not analysed | 53% of failures = classification errors | named | ✗ | P2: "architectural innovation alone may be insufficient" |
| G14 Exploiting dataset structure (one disease per image) | ✗ | ✗ | ✗ | ✗ | no paper uses it |
| G15 Image-loading bugs (EXIF) | ✗ | ✗ | ✗ | ✗ | 17 rotated images, 8 image–mask size mismatches |
| G16 Efficiency on edge devices | ✗ | ✗ | ✗ | ✗ | all measure on data-centre GPUs |
| G17 Healthy images / open-set | ✗ | ✗ | ✗ | ✗ | v7 has no healthy images |

✗ = gap present, ~ = partially addressed, ✓ = addressed, – = not applicable.

## B. How this work addresses each gap (measured on the locked test set unless stated)

| Gap | Our solution | Result |
|---|---|---|
| G1 | Val-only selection with a pre-declared rule; test plan committed to git before the single test run | protocol, git history |
| G2 | MD5 + pHash audit; de-duplicated test score for every model | A1+TTA de-dup test 47.98 / 63.06 (still > 46.24 / 59.97) |
| G3 | Released v7 split used and documented; paper/archive mismatch reported; other versions in a separate table | audit report, Table I |
| G4 | 3 seeds for baseline and proposed; mean ± std, 95% CI; paired image-level bootstrap | A1+TTA 48.42 ± 0.33 / 62.63 ± 1.24; Δ vs A0 +2.23 mIoU [0.34, 3.42], +3.46 mAcc [1.67, 4.65] |
| G5 | All our baselines re-trained under one protocol; our A0 reproduces the published ConvNeXt-L (45.97 / 59.97 vs 46.24 / 59.97); corrected leaderboard (ConvNeXt-B, SegFormer-B5) running | Table III |
| G6 | One component changed per ablation (A0–A5), identical schedule | Table V |
| G7 | Dual-metric tracking and selection rule (mIoU + mAcc)/2; Pareto analysis | both metrics improve: +2.52 / +4.00 vs published |
| G8 | Per-class IoU, rare/medium/frequent tertiles | rare-class mAcc 58.4 → 64.4, mIoU 46.4 → 49.7 |
| G9 | Lesion-component size bins (tiny/small/medium/large) | tiny-lesion recall 45.5 → 49.3, small 56.2 → 59.2 |
| G10 | 8 corruptions × 3 severities | proposed better in 21 / 24 settings (motion blur sev. 5 +3.9, downscale sev. 5 +4.4) |
| G11 | Zero-shot binary transfer to RiceSeg-5932 (no image overlap, verified) | lesion IoU 0.407 → 0.436 (A1), 0.458 (A5) |
| G12 | Seg-Grad-CAM + error maps on success/failure cases; quantitative error decomposition (localisation vs identity) | disease-ID accuracy on detected lesions 79.4% → 82.2%; lesion IoU 70.6% → 70.8% → gains come mainly from disease identity |
| G13 | Confusion analysis | top confusions are the *same pathogen on related hosts* (broccoli ↔ cauliflower alternaria, 64% of GT pixels) — a new, specific finding |
| G14 | Image-level disease head + single-disease fusion | main source of improvement |
| G15 | EXIF-safe loader, unit-tested | – |

## B2. Analyses added after the first draft (2026-12-06, saved predictions only)

Both are computed from `results/final/test/*/{confusion.npy,per_image.csv}` with
`scripts/analysis_ceiling_taxonomy.py`; neither requires new inference or a second test-set evaluation.

| Question | Method | Result (3 seeds, TTA) |
|---|---|---|
| How much of the score is spent on host attribution? | merge the 116 labels into 71 by stripping the host from the class name, recompute the same dataset-level metric | baseline 46.23 → 51.72 mIoU (tax 5.49), proposed 48.42 → 52.46 (tax 4.04); 1.45 of the 2.19-point gain is host-only labels |
| How much of the remaining error can any naming fix recover? | identity ceiling: keep the model's own lesion mask, give it the GT image disease (valid because one disease per image) | baseline ceiling 64.28 mIoU / 77.80 mAcc, proposed 64.69 / 78.59; the +2.19 gain decomposes into +0.41 masks and +1.78 naming |

The ceiling/conflation between the two accountings is documented in `docs/novelty_gap_analysis.md`; the paper reports
the merged and ceiling columns next to the official metric, never instead of it.

## C. Gaps still open (limitations / future work for our paper)
- **G16** edge-device efficiency not measured; TTA costs 659 ms vs 48 ms/image (RTX 5070).
- **G17** no healthy images → false-positive behaviour on healthy plants unknown; the single-disease prior assumes one disease
  per image and would fail on mixed infections.
- No multiclass cross-dataset benchmark exists with PlantSeg's taxonomy (only binary transfer possible).
- Without TTA the mIoU gain over our baseline is not significant (+0.24, CI includes 0); the mAcc gain is (p = 0.03).
- Same-pathogen/different-host confusion (G13) is identified **and now quantified** (5.5 mIoU host-attribution tax,
  Section "How much of the remaining error is naming?") but not solved; host-aware or hierarchical labels are the
  natural next step and are specified in `docs/novelty_gap_analysis.md` (P1, ~12 GPU-hours).
- Dense touching lesions (named by P1–P3) are not specifically addressed; instance-level methods remain open.
- Component novelty is limited (EncNet-style presence head; inverse-size weighting) — see docs/novelty_search.md.
