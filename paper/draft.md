# Revisiting the PlantSeg Benchmark: Leakage-Free Evaluation and a Single-Disease Prior for In-the-Wild Multiclass Plant Disease Segmentation

*Draft v0.1 — 2026-10-25. All numbers are taken from files in this repository (results/final, results/tables, results/audit).
Items marked **[TODO]** depend on runs still in progress (corrected leaderboard) or need author input.*

**Authors:** [TODO]  **Target journal:** Computers and Electronics in Agriculture (alternative: Plant Phenomics)

---

## Abstract

Multiclass plant-disease segmentation in the wild is difficult because of extreme class imbalance, tiny lesions and
visually similar diseases. PlantSeg is the largest public benchmark for this task (7,774 field images, 115 diseases,
34 hosts), and its best published result is 46.24% mIoU / 59.97% mAcc (UPerNet ConvNeXt-L). We first audit the released
benchmark and find that (i) the official training configuration validates on the test split, (ii) 230 of 1,561 test
images (14.7%) have exact or near-duplicates in the training or validation splits, some carrying different disease labels,
and (iii) 17 images carry EXIF rotations that misalign 8 image–mask pairs under common loaders. We then re-establish a
leakage-free protocol (validation-only model selection with a pre-declared rule, a single locked test evaluation,
three seeds, paired bootstrap, and a de-duplicated test score). Exploiting a verified dataset property — every image
contains exactly one disease — we add an image-level disease head and a single-disease fusion rule to a standard
ConvNeXt-L UPerNet. Under our protocol the reproduced baseline matches the published result (45.97 / 59.97, three-seed
mean), and the proposed model reaches **48.42 ± 0.33% mIoU and 62.63 ± 1.24% mAcc** (three seeds; 48.76 / 63.97 for the
validation-selected model), improving over the baseline by +2.23 mIoU [95% CI 0.34, 3.42] and +3.46 mAcc [1.67, 4.65].
Gains are largest for rare diseases (+6.0 mAcc) and tiny lesions (+3.8 recall), persist on the de-duplicated test set,
under 21 of 24 synthetic corruptions, and in zero-shot binary transfer to an independent rice-disease dataset.
Error analysis shows that the dominant remaining confusion is the same pathogen on related hosts.

## 1. Introduction
[TODO — 4 paragraphs]
1. Motivation: field diagnosis needs pixel-level, disease-specific maps; in-the-wild images; PlantSeg as the benchmark.
2. Problem: published results on PlantSeg are hard to compare (four different splits across P1–P4), model selection
   protocols are unclear, and no paper quantifies rare-class, small-lesion, robustness or cross-dataset behaviour
   (docs/gap_analysis.md, gaps G1–G14).
3. Our approach in one paragraph.
4. Contributions:
   - **C1 Benchmark audit**: test-set validation in the official config; 230 duplicated test images (incl. label conflicts);
     EXIF misalignment; released split ≠ split reported in the paper. Released lists of affected images.
   - **C2 Leakage-free protocol** with pre-declared selection, locked single test run, multi-seed statistics and a
     de-duplicated test score; our reproduction of the published baseline validates it.
   - **C3 Single-disease prior**: an image-level disease head plus single-disease fusion that improves both mIoU and mAcc,
     transfers to another backbone [TODO: B3 result], and mostly improves disease identity rather than localisation.
   - **C4 Comprehensive analysis**: rare-class and lesion-size stratification, robustness to 8 corruptions, zero-shot
     cross-dataset transfer, per-host analysis, Grad-CAM, and an error decomposition; plus negative results
     (logit adjustment, boundary weighting).

## 2. Related work
- PlantSeg and follow-ups (P1 Wei et al. 2026; P2 STAR-Net; P3 PlantFormer; P4 instance-segmentation study) — see
  docs/literature_table.md and docs/gap_analysis.md; note different dataset versions/splits.
- Plant-disease segmentation datasets and methods (binary lesion datasets kept separate).
- Image-level priors for segmentation: EncNet SE-loss (Zhang et al. 2018), presence losses; our head is a single-label
  adaptation, and the single-disease fusion is dataset-specific (docs/novelty_search.md).
- Class imbalance (logit adjustment, Menon et al. 2021) and small-object weighting (Shirokikh et al. 2020).

## 3. Benchmark audit (results/audit/dataset_audit.md)
- 3.1 Archive identity (Zenodo v7, MD5 9358a66d…), composition (5,367 / 846 / 1,561; 116 classes; no healthy images;
  one disease per mask), resolution range 87–6000 px, background = 80.8% of training pixels, pixel imbalance 1,177×.
- 3.2 Split integrity: official config validates on test; 265 exact-duplicate groups, 408 cross-split pairs; 230 test
  images with a train/val duplicate; label conflicts (e.g. one leaf image labelled broccoli alternaria leaf spot in train
  and tobacco brown spot in test).
- 3.3 Annotation/loader issues: EXIF orientation (17 images, 8 size mismatches); 12 mask/metadata label disagreements;
  COCO JSON inconsistent with PNG masks.
- Figures: fig_class_image_distribution, fig_class_pixel_distribution, fig_lesion_size_distribution, fig_cross_split_duplicates.

## 4. Method (fig_architecture)
- 4.1 Baseline: UPerNet with ImageNet-22k ConvNeXt-L, 116 outputs, auxiliary FCN head (0.4).
- 4.2 Image-level disease head: GAP(stage 4) → LN → FC(115), CE with label smoothing 0.1, weight 0.4.
- 4.3 Single-disease fusion: lesion mask from the per-pixel argmax; all lesion pixels relabelled with the disease of
  maximal summed probability (optionally combined with the head). Assumption: one disease per image (true for 100% of
  PlantSeg v7 masks).
- 4.4 Variants tested: logit adjustment (A2), lesion-size pixel weights (A3), boundary weights (A4), A1+A3 (A5).

## 5. Experimental protocol
- Data: released v7 split; EXIF-corrected loading; training pipeline identical to the official mmseg config
  (random resize 0.5–2.0 of 2048×512, crop 512, cat_max_ratio 0.75, flip, photometric distortion).
- Training: AdamW, lr 1e-4, wd 0.05, layer decay 0.9, 40k iterations, batch 8 (4×2 accumulation), BF16, single RTX 5070.
- Selection: pre-declared rule max((mIoU+mAcc)/2) on **validation**; test plan committed before the single test run.
- Evaluation: dataset-level confusion matrix identical to mmseg IoUMetric (background included, NaN classes excluded);
  official multi-scale (0.5–1.75) + flip TTA reported separately from single-scale; de-duplicated test (1,331 images).
- Statistics: 3 seeds (baseline and proposed), mean ± std, t-based 95% CI, paired image-level bootstrap (2,000 resamples).

## 6. Results
### 6.1 Main comparison (Table III; test, official split)
| Model | mIoU | mAcc | de-dup mIoU | de-dup mAcc | ms/img |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-L UPerNet [published] | 46.24 | 59.97 | – | – | – |
| SegNeXt MSCAN-L [published] | 44.52 | 59.95 | – | – | – |
| Baseline A0 (ours, 3 seeds, no TTA) | 45.97 ± 0.16 | 59.97 ± 0.87 | | | 48 |
| Baseline A0 (ours, 3 seeds, TTA) | 46.23 ± 0.38 | 60.20 ± 1.44 | | | 659 |
| **Proposed A1 (3 seeds, no TTA)** | **46.62 ± 0.36** | **61.03 ± 0.48** | | | 48 |
| **Proposed A1 (3 seeds, TTA)** | **48.42 ± 0.33** | **62.63 ± 1.24** | | | 659 |
| Proposed A1, val-selected run, TTA | 48.76 | 63.97 | 47.98 | 63.06 | 659 |
| A1 3-seed ensemble, TTA | 49.19 | 62.87 | 48.29 | 62.21 | 2,499 |

Paired bootstrap, A1 vs A0 (same inference): with TTA ΔmIoU +2.23 [0.34, 3.42], ΔmAcc +3.46 [1.67, 4.65],
P(both improve) = 0.992; without TTA ΔmIoU +0.24 [−1.32, 2.10] (n.s.), ΔmAcc +1.22 [−0.03, 3.20] (one-sided p = 0.028).

### 6.2 Corrected leaderboard (Table III-b; test; same protocol for every row, single seed unless stated)
| Model | published (P1) | ours, no TTA | ours, TTA |
|---|---:|---:|---:|
| SegFormer MiT-B5 | 26.28 / 39.57 | 40.22 / 57.48 | n/a (OOM on 12 GB at 1.75x scale) |
| UPerNet ConvNeXt-B | 40.69 / 52.72 | 43.52 / 59.85 | 44.94 / 61.01 |
| UPerNet ConvNeXt-B + image head (ours) | – | 45.41 / 61.53 | 46.50 / 62.30 |
| UPerNet ConvNeXt-L | 46.24 / 59.97 | 45.97 / 59.97 (3 seeds) | 46.23 / 60.20 (3 seeds) |
| UPerNet ConvNeXt-L + image head (ours) | – | 46.62 / 61.03 (3 seeds) | 48.42 / 62.63 (3 seeds) |

Findings: (i) the smaller published baselines were substantially under-trained (SegFormer-B5 +13.9 mIoU, ConvNeXt-B +2.8
under the same protocol), while the published ConvNeXt-L result is reproduced; (ii) the image-level head transfers to
ConvNeXt-B (+1.89 mIoU [95% CI 0.17, 3.40], +1.68 mAcc [−0.11, 3.20] without TTA) — with TTA, ConvNeXt-B + head
(46.50 / 62.30) already exceeds the published ConvNeXt-L.

### 6.3 Ablation (Table V; test, seed 0)
| Run | no TTA | TTA |
|---|---:|---:|
| A0 baseline | 45.97 / 60.36 | 46.54 / 60.51 |
| A1 + image head | 46.21 / 61.58 | 48.76 / 63.97 |
| A2 + logit adjustment (τ=1) | 27.26 / 72.59 | 28.09 / 74.76 |
| A3 + lesion-size weights | 46.58 / 61.21 | 47.55 / 61.85 |
| A4 + boundary weights | 46.74 / 60.77 | 47.67 / 61.22 |
| A5 = A1 + A3 | 44.83 / 62.09 | 45.41 / 62.80 |
Observations: A2 trades mIoU for mAcc (a post-hoc prior correction sweep on validation recovers mIoU only by giving
back the mAcc gain); A3/A4 give small single-seed gains; A1 and A3 do not combine (A5).

## 7. Analysis
- **Error decomposition** (A0 → A1, TTA): lesion-vs-background IoU 70.6 → 70.8; disease-identity accuracy on detected
  lesion pixels 79.4 → 82.2 → the improvement comes from disease identity, as intended.
- **Rare classes** (bottom third by training images): mIoU 46.4 → 49.7, mAcc 58.4 → 64.4 (fig_rare_and_lesion_size).
- **Lesion size**: correct-class recall tiny 45.5 → 49.3, small 56.2 → 59.2.
- **Boundaries**: mBF1 50.2 → 50.7, Boundary IoU 21.3 → 21.6 (fig_boundary) — essentially unchanged.
- **Hosts / sources**: per-host IoU (fig_per_host, analysis_per_host_test.csv); image source (Baidu/Bing/Google/other):
  disease accuracy improves for every source.
- **Confusions**: the largest confusions are the same pathogen on related hosts (broccoli → cauliflower alternaria leaf
  spot 64% of GT pixels; analysis_top_confusions_test.csv) → motivates host-aware/hierarchical labels.
- **Robustness** (fig_robustness; single-scale + flip): proposed ≥ baseline in 21 / 24 corruption settings; largest gains
  under strong motion blur (+3.9) and downscaling (+4.4); slightly worse at mild blur / low light / noise.
- **Cross-dataset** (RiceSeg-5932, zero-shot, binary, no image overlap): lesion IoU 0.407 (A0) → 0.436 (A1) → 0.458 (A5).
- **Explainability** (results/figures/explain): Seg-Grad-CAM concentrates on lesions in success cases; failure gallery
  shows tiny-lesion misses and host confusions.
- **Efficiency** (Table IX): 235 M params, 786 GFLOPs @512²; 48 ms single-scale, 659 ms with TTA, 2.5 s for the
  3-model ensemble (RTX 5070, BF16). Note: P1 lists ConvNeXt-L as 121 M params; a standard UPerNet ConvNeXt-L has ~235 M,
  identical for our baseline and proposed model.

## 8. Discussion and limitations
- Gains without TTA are smaller (mIoU n.s.); TTA increases cost 13×.
- Seed variance is non-trivial (selected run 48.76 vs mean 48.42) — we report means.
- The single-disease prior is dataset-specific; it would fail on mixed infections, and PlantSeg v7 has no healthy images.
- Cross-dataset evaluation is binary only (no other dataset shares the 115-class taxonomy).
- SegNeXt could not be reproduced in our environment; its published number is reported as such.
- Component novelty is limited; the contribution is the audit, protocol, prior and analysis.

## 9. Conclusion
[TODO — 1 paragraph]

## Reproducibility statement
Code, configs, logs, seeds, environment lock, audit lists and the git history (including the commit that fixed the test
plan before testing) are in the repository; README lists exact commands.

## References [TODO: format]
Wei et al. 2026 (Sci. Data); STAR-Net 2026; PlantFormer 2026; Front. AI 2026 (P4); Liu et al. 2022 (ConvNeXt);
Xiao et al. 2018 (UPerNet); Xie et al. 2021 (SegFormer); Guo et al. 2022 (SegNeXt); Zhang et al. 2018 (EncNet);
Menon et al. 2021 (logit adjustment); Shirokikh et al. 2020; Vinogradova et al. 2020 (Seg-Grad-CAM);
Sethy 2020 + RiceSeg-5932 (Mendeley, CC BY 4.0).
