# PlantSeg v7 Q1 Research — Full Work Plan (status as of 2026-10-08)

Legend: [x] done and verified · [ ] not started · numbers marked *(est.)* are planning estimates, not results.

## 0. Verified literature anchor (Scientific Data 2026, doi:10.1038/s41597-025-06513-4, PMC12891534)
Same 7,774 images / 115 diseases as our v7 archive. Published (not reproduced) results, top rows:

| Model | Params | mIoU | mAcc |
|---|---:|---:|---:|
| ConvNeXt-L (UPerNet) | 121M | **46.24** | **59.97** |
| SegNeXt MSCAN-L | 49M | 44.52 | 59.95 |
| UPerNet Swin-L | 232M | 42.36 | 56.67 |
| SegNeXt MSCAN-B | 28M | 42.05 | 56.30 |
| ConvNeXt-B | 89M | 40.69 | 52.72 |
| DeepLabV3 R50 | 42M | 17.24 | 37.95 |

Discrepancies to report in the paper:
- Paper states split 5,442 / 777 / 1,555; the released v7 archive has **5,367 / 846 / 1,561**. Published numbers may not be on the exact released split.
- Paper states SGD lr 1e-3, bs 16; repo configs use AdamW 6e-5 and validate on the **test** folder.
- Later work on PlantSeg (STAR-Net 41.13/52.67, PlantFormer 41.78 mIoU; Frontiers Plant Sci 2026) uses the older ">11,400 image" description and 80/10/10 split → **not directly comparable**; listed separately.

## 1. Data (Stage A) — DONE
- [x] Archive MD5 verified, full audit, figures, leakage/duplicate/EXIF analysis (`results/audit/dataset_audit.md`).
- [ ] Freeze manifests: `data/manifest_{train,val,test}.csv` + `data/test_dedup.csv` (test minus 230 duplicated images).

## 2. Foundations (Stage B)
- [ ] Separate conda env `plantseg-q1` (clone of working torch 2.13/cu132; pin versions). Decide mmseg vs. pure PyTorch+timm
      (mmseg 1.x has no official support for torch 2.13 / CUDA 13 → pure PyTorch + timm/HF backbones is the safer path).
- [ ] EXIF-safe dataset + augmentations matching the official pipeline (resize short side 512, ratio 0.5–2.0, crop 512, flip, photometric).
- [ ] Confusion-matrix evaluator replicating mmseg `IoUMetric` exactly (116 classes, background included, NaN-classes excluded,
      dataset-wide accumulation) + Dice, pixel acc, Boundary F1/IoU, size-bin and rare-class metrics. Hand-computed unit tests.
- [ ] Unit tests: label range, output shape 116, EXIF pairing, val/test separation, checkpoint resume, 1-batch overfit.
- [ ] GPU profiling (VRAM/throughput per backbone × resolution). Requires the GPU to be free of the other job.

## 3. Baselines (Stage C) — goal: a *local* number to beat, same protocol
- [ ] B0 cheap: SegFormer-B2 or DeepLabV3+ R50 (sanity vs. published row).
- [ ] B1 reference: UPerNet ConvNeXt-B/L (ImageNet-22k) — the published-best family; feasibility at 12 GB with BF16 + checkpointing to be measured.
- [ ] B2 modern backbones (candidate list, pick by short val pilots): ConvNeXt-V2 (FCMAE-22k), DINOv2/DINOv3 ViT-B/L + adapter,
      EVA-02, Swin-V2; heads: UPerNet vs. Mask2Former.
- Selection on **val only**. Test is run once per final model.

## 4. Proposed method (Stages D–G) — each component kept only if val ablation supports it
Data-driven hypotheses from the audit:
- **H1 Single-disease consistency** (audit: 100% of masks contain exactly one disease). Decouple *where* (lesion vs. background)
  from *what* (image-level disease), e.g. an image-level classification head whose prediction gates/reassigns pixel classes.
  Requires a novelty search (related: image-level priors / class-presence heads in semantic seg).
  Analysis first: decompose current errors into localisation error (binary lesion IoU) vs. disease-identity error.
- **H2 Frequency-aware learning** (pixel imbalance 1,177×): logit adjustment, class-balanced/RCS sampling, Dice/Lovász terms;
  frequencies from train only.
- **H3 Scale-aware refinement** (30% of lesion components < 0.1% of image): high-res skip / multi-scale decoder; possibly
  higher-res inference or sliding window.
- **H4 Boundary refinement**: boundary loss/auxiliary edge head; judged by Boundary F1.
- **H5 Fine-grained discrimination** (only if confusion analysis shows same-host disease confusions dominate): prototype/contrastive.

## 5. Ablations & statistics (Stage H)
- [ ] A0–A9 as specified; mIoU + mAcc for each; Pareto plot on val.
- [ ] 3 seeds (5 if budget allows) for baseline vs. final; mean ± std, 95% CI; paired image-level bootstrap on test.

## 6. Generalization, robustness, explainability, cross-dataset (secondary, separate tables)
- **Robustness**: ImageNet-C style corruptions on test (blur, JPEG, noise, brightness/low-light, shadow, occlusion, downscale).
- **Lesion-size / rare-class / per-host** breakdowns.
- **Source-shift generalization**: filenames encode source (Bing/Google/Baidu/other) → leave-one-source-out experiment
  (secondary protocol, clearly separated).
- **De-duplicated test** score for every final model.
- **Explainability**: Seg-Grad-CAM for chosen classes, image-level head attribution (Integrated Gradients via captum, installed),
  error decomposition (localisation vs. identity), confusion matrices grouped by host, failure-case gallery.
- **Cross-dataset**: no external dataset shares PlantSeg's 115-class taxonomy → binary lesion transfer only (zero-shot,
  model trained on PlantSeg, lesion = any disease class) to public leaf-disease segmentation sets; plus class-matched subsets
  where label names overlap (e.g. apple scab/rust). Candidates to verify (availability, licence, annotation type) before use.
  Reported in its own table, never mixed into the multiclass benchmark.

## 7. Compute budget *(est., to be replaced by measurements)*
~20–30 full training runs (baselines, ablations, seeds). If one 512×512 run of a base-size model takes ~8–15 h on the RTX 5070,
the total is roughly 200–400 GPU-hours (≈ 1.5–3 weeks of exclusive GPU time). Large (L-size) backbones may not fit or may be too slow;
this will be decided from profiling, not assumed.

## 8. Deliverables
Tables I–IX, figures 1–14, experiment registry (`experiments/registry.jsonl`), research log, README with exact commands, paper draft.
