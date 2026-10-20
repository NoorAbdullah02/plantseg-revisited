# Novelty search (2026-10-20) — what is and is NOT new

Search-engine based, abstracts/snippets only; full texts must be read before submission.

| Our component | Closest prior work found | Verdict |
|---|---|---|
| A1 image-level disease head (auxiliary classification loss on pooled backbone features) | EncNet / SE-loss — image-level class-presence prediction as an auxiliary loss for semantic segmentation (Zhang et al., CVPR 2018, arXiv:1803.08904); presence losses with GAP + BCE (arXiv:1802.00509); joint seg+cls designs for plant disease (e.g. ViT-U-Net, Springer 2026, doi:10.1007/s44163-026-01006-8) | **Not novel as a training component.** Must be presented as an adaptation (single-label softmax head instead of multi-label presence). |
| Single-disease fusion at inference (relabel all predicted lesion pixels with one image-level disease) | No source found that applies this exact inference-time constraint; it is a direct consequence of a dataset property verified in our audit (every PlantSeg v7 mask contains exactly one disease) | **Modest, dataset-specific contribution.** Claim only: "exploiting a verified dataset property"; cannot be claimed as a general segmentation method. Must state the assumption fails for multi-disease images. |
| A3 lesion-size-aware pixel weights (inverse sqrt of component area, capped) | Inverse lesion-volume weighting (Shirokikh et al., MICCAI 2020, arXiv:2007.10033); 1/sqrt(V) per-component weights (arXiv:2604.10130); component-adaptive losses (arXiv:2604.08015); blob loss | **Not novel.** Cite Shirokikh et al.; present as a transfer to plant-disease segmentation. |
| A2 logit adjustment | Menon et al., ICLR 2021 | Not novel (negative result on this benchmark: trades mIoU for mAcc). |
| A4 boundary-band weighting | Standard boundary-weighted CE (U-Net weight maps and many successors) | Not novel (no gain here). |
| Multi-scale + flip TTA, model ensembles | Standard; official PlantSeg config contains the same TTA ratios | Not novel; reported separately with cost. |

## Defensible contributions (to be confirmed by the final test results)
1. **Benchmark audit of PlantSeg v7**: official config validates on the test split; 230/1,561 test images (15%) have exact/near
   duplicates in train/val, some with conflicting disease labels; 17 EXIF-rotated images (8 image–mask size mismatches);
   released split differs from the split reported in the paper.
2. **Leakage-free protocol**: validation-only model selection with a pre-declared rule, single locked test evaluation,
   de-duplicated test score, multi-seed statistics.
3. **Error decomposition** (lesion localisation vs disease identity) and the **single-disease consistency** analysis
   showing that disease identity is a major error source — motivating the image-level prior.
4. Empirical results vs the published benchmark — **only if confirmed on test** (val currently above 46.24 / 59.97).

Do NOT claim a new architecture. The working name "SFA-PlantSeg" should not be used unless a genuinely new component is added
and validated.
