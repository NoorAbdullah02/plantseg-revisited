# Paper tables (auto-generated; provenance in brackets)

## Table I — Related work on PlantSeg multiclass segmentation [pub]

Original benchmark — Wei et al., *Scientific Data* (2026), doi:10.1038/s41597-025-06513-4 (PMC12891534)
Dataset as described: 7,774 images, 115 diseases, split 70/10/20 stated as 5,442 / 777 / 1,555.
Released v7 archive (Zenodo 17719108, MD5 9358a66d…) actually contains 5,367 / 846 / 1,561 (this project's audit).
Optimiser stated: SGD lr 1e-3, momentum 0.9, wd 5e-4, batch 16 (iterations/crop not stated).
The authors' public code (`tqwei05/PlantSeg@1a3dd4d`) uses AdamW and points the validation loader at the TEST folder.

| Method | Backbone | Params | mIoU | mAcc |
|---|---|---:|---:|---:|
| MobileNetV3 | — | 5M | 10.22 | 17.15 |
| DeepLabv3 | ResNet-50 | 42M | 17.24 | 37.95 |
| DeepLabv3 | ResNet-101 | 61M | 20.72 | 40.63 |
| PSPNet | ResNet-50 | 47M | 21.44 | 36.28 |
| PSPNet | ResNet-101 | 66M | 22.81 | 39.00 |
| DeepLabv3+ | ResNet-50 | 44M | 25.08 | 40.66 |
| DeepLabv3+ | ResNet-101 | 63M | 27.18 | 42.29 |
| CCNet | ResNet-50 | 48M | 27.12 | 36.62 |
| CCNet | ResNet-101 | 67M | 30.15 | 39.98 |
| SegFormer | MiT-B5 | 85M | 26.28 | 39.57 |
| BEiT | BEiT-B | 86M | 24.77 | 38.83 |
| BEiT | BEiT-L | 307M | 27.60 | 43.49 |
| SAN | ViT-B/16 | 158M | 34.79 | 50.19 |
| SAN | ViT-L/14 | 437M | 36.91 | 52.81 |
| UPerNet | Swin-B | 120M | 38.67 | 53.44 |
| UPerNet | Swin-L | 232M | 42.36 | 56.67 |
| SegNeXt | MSCAN-B | 28M | 42.05 | 56.30 |
| SegNeXt | MSCAN-L | 49M | 44.52 | 59.95 |
| UPerNet | ConvNeXt-B | 89M | 40.69 | 52.72 |
| UPerNet | ConvNeXt-L | 121M | **46.24** | **59.97** |

## B. Later work reporting PlantSeg multiclass results (different dataset description / split → separate)
| Paper | Venue | Data description | Split | mIoU | mAcc |
|---|---|---|---|---:|---:|
| STAR-Net (DPW-Loss, Swin) | Front. Plant Sci. 2026, doi:10.3389/fpls.2025.1706072 | ">11,400 images", 115 classes | 80/10/10 | 41.13 ± 0.13 | 52.67 ± 0.13 |
| PlantFormer | Front. Plant Sci. 2026, doi:10.3389/fpls.2026.1853571 (PMC13350167) | ">11,400 images", 115 classes | 80/20 | 41.78 | 56.13 |

Both report SegFormer MiT-B2 40.66 / 55.24 and DeepLabV3+ R101 27.18 / 42.29 (the latter identical to the original
table, suggesting copied baseline numbers). PlantFormer's task type must be re-checked in the full text before citing
(an automated summary described it as binary while reporting multiclass baseline numbers).

## Table II — PlantSeg v7 dataset statistics [measured, results/audit]

| statistic                        |        value |
|:---------------------------------|-------------:|
| total_images                     |  7774        |
| train_images                     |  5367        |
| val_images                       |   846        |
| test_images                      |  1561        |
| disease_categories               |   115        |
| plant_hosts                      |    34        |
| semantic_classes_incl_background |   116        |
| unique_resolutions               |  3895        |
| train_background_pixel_frac      |     0.808158 |
| train_imbalance_pixels_max/min   |  1177.18     |
| total_lesion_components          | 56609        |

Test images with exact/near duplicates in train/val: 230 / 1,561 (results/audit/test_images_with_trainval_duplicates.csv).

## Table III/IV — Main comparison on the official PlantSeg v7 test split

| Model | mIoU | mAcc | mIoU (de-dup test) | mAcc (de-dup test) | latency ms |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-L UPerNet, Wei et al. 2026 [pub; checkpoint selected on test by the official config] | 46.24 | 59.97 | – | – | – |
| SegNeXt MSCAN-L, Wei et al. 2026 [pub] | 44.52 | 59.95 | – | – | – |
| A0 ConvNeXt-L UPerNet, reproduced, no TTA [ours-test] | 45.97 | 60.36 | 44.85 | 59.30 | 48 |
| A0 + official multi-scale/flip TTA [ours-test] | 46.54 | 60.51 | 45.20 | 59.58 | 659 |
| **Proposed (A1), no TTA** [ours-test] | 46.21 | 61.58 | 45.27 | 60.92 | 48 |
| **Proposed (A1) + TTA** [ours-test] | 48.76 | 63.97 | 47.98 | 63.06 | 659 |
| Ensemble (val-selected) [ours-test] | 49.19 | 62.87 | 48.29 | 62.21 | 2499 |
| SegFormer MiT-B5, our protocol, no TTA [ours-test] (published 26.28/39.57) | 40.22 | 57.48 | 38.65 | 56.24 | 51 |
| UPerNet ConvNeXt-B, our protocol, no TTA [ours-test] (published 40.69/52.72) | 43.52 | 59.85 | 42.60 | 58.69 | 41 |
| ConvNeXt-B + image head (A1 on another backbone), no TTA [ours-test] | 45.41 | 61.53 | 44.14 | 60.18 | 41 |
| UPerNet ConvNeXt-B + TTA [ours-test] | 44.94 | 61.01 | 44.29 | 59.83 | 543 |
| ConvNeXt-B + image head + TTA [ours-test] | 46.50 | 62.30 | 45.28 | 60.77 | 544 |

## Table V — Ablation (single seed; test, with and without TTA) [ours-test]

| Run | mIoU (no TTA) | mAcc (no TTA) | mIoU (TTA) | mAcc (TTA) |
|---|---:|---:|---:|---:|
| A0 baseline | 45.97 | 60.36 | 46.54 | 60.51 |
| A1 + image-level head | 46.21 | 61.58 | 48.76 | 63.97 |
| A2 + logit adjustment | 27.26 | 72.59 | 28.09 | 74.76 |
| A3 + lesion-size weights | 46.58 | 61.21 | 47.55 | 61.85 |
| A4 + boundary weights | 46.74 | 60.77 | 47.67 | 61.22 |
| A5 = A1 + A3 | 44.83 | 62.09 | 45.41 | 62.80 |

## Table VI — Multi-seed (3 seeds) mean ± std, 95% CI half-width [ours-test]

| family                   | mode   |   n_seeds |   mIoU_mean |   mIoU_std |   mAcc_mean |   mAcc_std |   mIoU_ci95_halfwidth |   mAcc_ci95_halfwidth | published_ConvNeXt-L   |
|:-------------------------|:-------|----------:|------------:|-----------:|------------:|-----------:|----------------------:|----------------------:|:-----------------------|
| A0_baseline              | plain  |         3 |       45.97 |       0.16 |       59.97 |       0.87 |                  0.4  |                  2.16 | 46.24 / 59.97          |
| A0_baseline              | tta    |         3 |       46.23 |       0.38 |       60.2  |       1.44 |                  0.95 |                  3.58 | 46.24 / 59.97          |
| A1_clshead               | plain  |         3 |       46.62 |       0.36 |       61.03 |       0.48 |                  0.9  |                  1.18 | 46.24 / 59.97          |
| A1_clshead               | tta    |         3 |       48.42 |       0.33 |       62.63 |       1.24 |                  0.81 |                  3.09 | 46.24 / 59.97          |
| A2_logitadj              | plain  |         1 |       27.26 |     nan    |       72.59 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A2_logitadj              | tta    |         1 |       28.09 |     nan    |       74.76 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A3_sizeweight            | plain  |         1 |       46.58 |     nan    |       61.21 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A3_sizeweight            | tta    |         1 |       47.55 |     nan    |       61.85 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A4_boundaryweight        | plain  |         1 |       46.74 |     nan    |       60.77 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A4_boundaryweight        | tta    |         1 |       47.67 |     nan    |       61.22 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A5_clshead_sizeweight    | plain  |         1 |       44.83 |     nan    |       62.09 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| A5_clshead_sizeweight    | tta    |         1 |       45.41 |     nan    |       62.8  |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| B1_segformer_b5          | plain  |         1 |       40.22 |     nan    |       57.48 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| B2_convnext_base         | plain  |         1 |       43.52 |     nan    |       59.85 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| B2_convnext_base         | tta    |         1 |       44.94 |     nan    |       61.01 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| B3_convnext_base_clshead | plain  |         1 |       45.41 |     nan    |       61.53 |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| B3_convnext_base_clshead | tta    |         1 |       46.5  |     nan    |       62.3  |     nan    |                nan    |                nan    | 46.24 / 59.97          |
| ENSEMBLE                 | tta    |         1 |       49.19 |     nan    |       62.87 |     nan    |                nan    |                nan    | 46.24 / 59.97          |

Paired image-level bootstrap (tta, 2000 resamples, 1561 test images): ΔmIoU = 2.23 [95% CI 0.34, 3.42], ΔmAcc = 3.46 [95% CI 1.67, 4.65], P(both improve) = 0.992.

Paired image-level bootstrap (plain, 2000 resamples, 1561 test images): ΔmIoU = 0.24 [95% CI -1.32, 2.10], ΔmAcc = 1.22 [95% CI -0.03, 3.20], P(both improve) = 0.644.

## Table VII — Rare-class and lesion-size analysis [ours-test]

|                        | 0                  | 1                 |
|:-----------------------|:-------------------|:------------------|
| model                  | A0_baseline_s0_tta | A1_clshead_s0_tta |
| lesion_IoU             | 0.7062             | 0.7077            |
| lesion_recall          | 0.8159             | 0.8372            |
| mIoU_rare              | 0.4638             | 0.4969            |
| mAcc_rare              | 0.584              | 0.6437            |
| mIoU_medium            | 0.359              | 0.3956            |
| mAcc_medium            | 0.51               | 0.5599            |
| mIoU_frequent          | 0.5589             | 0.5575            |
| mAcc_frequent          | 0.7089             | 0.7057            |
| lesion_recall_tiny     | 0.4549             | 0.4929            |
| lesion_detect50_tiny   | 0.4808             | 0.5255            |
| n_lesions_tiny         | 3132               | 3132              |
| lesion_recall_small    | 0.562              | 0.5915            |
| lesion_detect50_small  | 0.6032             | 0.6327            |
| n_lesions_small        | 4746               | 4746              |
| lesion_recall_medium   | 0.6136             | 0.6408            |
| lesion_detect50_medium | 0.6605             | 0.6837            |
| n_lesions_medium       | 1900               | 1900              |
| lesion_recall_large    | 0.672              | 0.6845            |
| lesion_detect50_large  | 0.7199             | 0.7223            |
| n_lesions_large        | 1289               | 1289              |

## Table VIII — Robustness (test, single-scale + flip, mIoU) and cross-dataset (RiceSeg, binary, zero-shot)

|                       |   A0_baseline_s0 |   A1_clshead_s0 |
|:----------------------|-----------------:|----------------:|
| ('downscale', 1)      |            47.37 |           47.83 |
| ('downscale', 3)      |            42.94 |           44.06 |
| ('downscale', 5)      |            31.21 |           35.58 |
| ('gaussian_blur', 1)  |            46.13 |           45.2  |
| ('gaussian_blur', 3)  |            29.69 |           32.74 |
| ('gaussian_blur', 5)  |            14.27 |           17.66 |
| ('gaussian_noise', 1) |            45.37 |           46.66 |
| ('gaussian_noise', 3) |            43.82 |           43.78 |
| ('gaussian_noise', 5) |            39.91 |           40.45 |
| ('jpeg', 1)           |            44.9  |           45.66 |
| ('jpeg', 3)           |            43.61 |           44.29 |
| ('jpeg', 5)           |            30.81 |           32.37 |
| ('low_light', 1)      |            44    |           43.63 |
| ('low_light', 3)      |            38.23 |           40.39 |
| ('low_light', 5)      |            32.87 |           34.7  |
| ('motion_blur', 1)    |            42.75 |           42.93 |
| ('motion_blur', 3)    |            30.34 |           34.22 |
| ('motion_blur', 5)    |            14.49 |           18.41 |
| ('occlusion', 1)      |            44.54 |           45.26 |
| ('occlusion', 3)      |            40.1  |           40.8  |
| ('occlusion', 5)      |            31.06 |           31.76 |
| ('shadow', 1)         |            46.18 |           46.95 |
| ('shadow', 3)         |            45.05 |           46.09 |
| ('shadow', 5)         |            43.77 |           45.28 |

| model                            |   lesion_IoU |   lesion_Dice |   precision |   recall |   lesion_BF1 |   mean_image_IoU |   frac_pred_rice_disease |   IoU_Bacterialblight |   IoU_Blast |   IoU_Brownspot |   IoU_Tungro |
|:---------------------------------|-------------:|--------------:|------------:|---------:|-------------:|-----------------:|-------------------------:|----------------------:|------------:|----------------:|-------------:|
| riceseg_A0_baseline_s0           |       0.4067 |        0.5782 |      0.7111 |   0.4872 |       0.5087 |           0.4048 |                   0.4263 |                0.3233 |      0.5213 |          0.4838 |       0.2787 |
| riceseg_A1_clshead_s0            |       0.4358 |        0.6071 |      0.7098 |   0.5303 |       0.5202 |           0.4259 |                   0.5125 |                0.3582 |      0.5425 |          0.5367 |       0.2441 |
| riceseg_A5_clshead_sizeweight_s0 |       0.4579 |        0.6281 |      0.6471 |   0.6102 |       0.5641 |           0.4562 |                   0.3923 |                0.4197 |      0.5138 |          0.4838 |       0.4031 |

## Table IX — Efficiency (RTX 5070, BF16)

| model                        | backbone                |   params_M |   GFLOPs_512 |
|:-----------------------------|:------------------------|-----------:|-------------:|
| A0_baseline                  | convnext_large.fb_in22k |     234.96 |        785.8 |
| A1_clshead                   | convnext_large.fb_in22k |     235.14 |        785.9 |
| A3_sizeweight                | convnext_large.fb_in22k |     234.96 |        785.8 |
| A5_clshead_sizeweight        | convnext_large.fb_in22k |     235.14 |        785.9 |
| pilot_convnext_base_fb_in22k | convnext_base.fb_in22k  |     122.07 |        584.1 |

Note: the published table lists ConvNeXt-L with 121M params; a standard UPerNet ConvNeXt-L has ~235M (ours, A0 included). Our A0 uses the same architecture as our proposed model, so gains are not due to model size.

| run                            | tta   |   latency_ms |   params_M |   peak_mem_gb |   mIoU |
|:-------------------------------|:------|-------------:|-----------:|--------------:|-------:|
| A2_logitadj_s0_plain           | False |        48.08 |     234.96 |          3.08 |  27.26 |
| A2_logitadj_s0_tta             | True  |       659.92 |     234.96 |          8.92 |  28.09 |
| A4_boundaryweight_s0_plain     | False |        47.61 |     234.96 |          3.08 |  46.74 |
| A5_clshead_sizeweight_s0_plain | False |        47.63 |     235.14 |          3.08 |  44.83 |
| A0_baseline_s0_plain           | False |        47.59 |     234.96 |          3.08 |  45.97 |
| A4_boundaryweight_s0_tta       | True  |       659.14 |     234.96 |          8.92 |  47.67 |
| A0_baseline_s0_tta             | True  |       658.89 |     234.96 |          8.92 |  46.54 |
| A5_clshead_sizeweight_s0_tta   | True  |       659.6  |     235.14 |          8.92 |  45.41 |
| A1_clshead_s0_plain            | False |        47.57 |     235.14 |          3.08 |  46.21 |
| A3_sizeweight_s0_tta           | True  |       659.21 |     234.96 |          8.92 |  47.55 |
| A1_clshead_s0_tta              | True  |       659.33 |     235.14 |          8.92 |  48.76 |
| A3_sizeweight_s0_plain         | False |        47.57 |     234.96 |          3.08 |  46.58 |

## Table X — Host-merged taxonomy and identity ceiling (post-hoc, locked predictions) [ours-test]

| Model | mIoU | host-merged mIoU | identity ceiling mIoU | mAcc | host-merged mAcc | identity ceiling mAcc |
|---|---:|---:|---:|---:|---:|---:|
| A0 baseline, no TTA | 45.97 | 51.30 | 64.08 | 60.36 | 65.36 | 77.39 |
| A0 baseline, TTA | 46.54 | 51.71 | 64.59 | 60.51 | 65.43 | 77.66 |
| A1 proposed, no TTA | 46.21 | 52.05 | 64.12 | 61.58 | 67.58 | 79.34 |
| A1 proposed, TTA | 48.76 | 52.66 | 64.90 | 63.97 | 68.39 | 80.21 |

Identity ceiling: the model's own lesion mask with every predicted lesion pixel given the ground-truth image disease (valid because each PlantSeg mask contains exactly one disease). Host-merged: the 116 labels merged into 71 by removing the host from the class name. Rows are the single validation-selected run; three-seed means are in results/tables/analysis_ceiling_taxonomy_seeds.csv.
