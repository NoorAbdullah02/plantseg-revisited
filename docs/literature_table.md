# Table I — Verified related work on PlantSeg multiclass segmentation (status 2026-10-08)

Source of every number is given. "Protocol" notes differences that make numbers NOT directly comparable.

## A. Original benchmark — Wei et al., *Scientific Data* (2026), doi:10.1038/s41597-025-06513-4 (PMC12891534)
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

## C. Excluded
- Binary lesion-vs-background studies (incl. the 66.57% hybrid Transformer-CNN preprint): different task, not in leaderboard.
