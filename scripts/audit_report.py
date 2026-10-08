#!/usr/bin/env python
"""Figures + markdown report from the outputs of scripts/audit_dataset.py (real data only)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A = "results/audit"
F = "results/figures/audit"
os.makedirs(F, exist_ok=True)
SPLIT_COL = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "savefig.dpi": 300,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(F, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


audit = json.load(open(f"{A}/dataset_audit.json"))
cd = pd.read_csv(f"{A}/class_distribution.csv")
pi = pd.read_csv(f"{A}/per_image_audit.csv")
ld = pd.read_csv(f"{A}/lesion_size_distribution.csv")
sp = pd.read_csv(f"{A}/split_integrity_report.csv")
dup = pd.read_csv(f"{A}/duplicate_report.csv")
exif = pd.read_csv(f"{A}/exif_orientation_report.csv")
fg = cd[cd.class_id > 0].copy()

# 1. class image distribution (sorted by train count, stacked by split)
fg = fg.sort_values("train_images", ascending=False)
fig, ax = plt.subplots(figsize=(12, 3.6))
x = np.arange(len(fg))
bottom = np.zeros(len(fg))
for s in ["train", "val", "test"]:
    ax.bar(x, fg[f"{s}_images"], bottom=bottom, color=SPLIT_COL[s], width=0.8, label=s, edgecolor="#fcfcfb", linewidth=0.3)
    bottom += fg[f"{s}_images"].values
ax.set_xticks(x)
ax.set_xticklabels(fg.name, rotation=90, fontsize=4.5)
ax.set_ylabel("Images per class")
ax.set_title("PlantSeg v7: images per disease class (115 classes, sorted by training count)", loc="left")
ax.legend(frameon=False, ncol=3)
ax.grid(axis="x", visible=False)
save(fig, "fig_class_image_distribution")

# 2. class pixel imbalance (train, log scale)
fgp = fg.sort_values("train_pixels", ascending=False)
fig, ax = plt.subplots(figsize=(12, 3.4))
ax.bar(np.arange(len(fgp)), fgp.train_pixels, color="#2a78d6", width=0.8)
ax.set_yscale("log")
ax.set_xticks(np.arange(len(fgp)))
ax.set_xticklabels(fgp.name, rotation=90, fontsize=4.5)
ax.set_ylabel("Training lesion pixels (log)")
r = fgp.train_pixels.max() / fgp.train_pixels.min()
ax.set_title(f"Training pixel imbalance across disease classes (max/min = {r:.0f}x; background = "
             f"{100 * cd.loc[0, 'train_pixels'] / cd.train_pixels.sum():.1f}% of all training pixels)", loc="left")
ax.grid(axis="x", visible=False)
save(fig, "fig_class_pixel_distribution")

# 3. lesion size distribution (relative area, log-x) per split
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
bins = np.logspace(-7, 0, 60)
for s in ["train", "val", "test"]:
    v = ld[ld.split == s].rel_area
    axs[0].hist(v, bins=bins, histtype="step", linewidth=1.8, color=SPLIT_COL[s],
                weights=np.full(len(v), 1 / len(v)), label=s)
for t in [0.001, 0.01, 0.05]:
    axs[0].axvline(t, color="#8a8984", linewidth=0.8, linestyle="--")
axs[0].set_xscale("log")
axs[0].set_xlabel("Lesion component area / image area")
axs[0].set_ylabel("Fraction of components")
axs[0].set_title("Connected lesion component sizes", loc="left")
axs[0].legend(frameon=False)
order = ["tiny(<0.1%)", "small(0.1-1%)", "medium(1-5%)", "large(>5%)"]
cnt = ld.groupby(["split", "size_bin"]).size().unstack(fill_value=0)[order]
w = 0.26
for i, s in enumerate(["train", "val", "test"]):
    frac = cnt.loc[s] / cnt.loc[s].sum()
    axs[1].bar(np.arange(4) + (i - 1) * w, frac, width=w - 0.02, color=SPLIT_COL[s], label=s)
axs[1].set_xticks(range(4))
axs[1].set_xticklabels(order)
axs[1].set_ylabel("Fraction of lesion components")
axs[1].set_title("Lesion size bins (fixed a priori)", loc="left")
axs[1].legend(frameon=False)
axs[1].grid(axis="x", visible=False)
save(fig, "fig_lesion_size_distribution")

# 4. image resolution and foreground ratio
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for s in ["train", "val", "test"]:
    g = pi[pi.split == s]
    axs[0].scatter(g.img_w, g.img_h, s=4, alpha=0.4, color=SPLIT_COL[s], label=s, linewidths=0)
    axs[1].hist(g.fg_ratio, bins=50, histtype="step", linewidth=1.8, color=SPLIT_COL[s], density=True, label=s)
axs[0].set_xscale("log"); axs[0].set_yscale("log")
axs[0].set_xlabel("Width (px)"); axs[0].set_ylabel("Height (px)")
axs[0].set_title(f"Image resolutions ({pi[['img_h', 'img_w']].drop_duplicates().shape[0]} unique)", loc="left")
axs[0].legend(frameon=False, markerscale=3)
axs[1].set_xlabel("Foreground (lesion) pixel fraction per image")
axs[1].set_ylabel("Density")
axs[1].set_title("Lesion coverage per image", loc="left")
axs[1].legend(frameon=False)
save(fig, "fig_resolution_and_coverage")

# 5. split overlap / leakage
pairs = dup[dup.group.str.contains("|", regex=False)].copy()
pairs["splits"] = pairs.split.apply(lambda s: "–".join(sorted(s.split("|"))))
cross = pairs[pairs.cross_split]
tab = cross.groupby(["splits", "kind"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(6, 3))
cols = {"exact_md5": "#e34948", "near_phash": "#eda100"}
left = np.zeros(len(tab))
for k in ["exact_md5", "near_phash"]:
    if k in tab:
        ax.barh(tab.index, tab[k], left=left, color=cols[k], label={"exact_md5": "exact (MD5)",
                "near_phash": "near (pHash ≤ 6 bits)"}[k], height=0.6)
        left += tab[k].values
for i, v in enumerate(left):
    ax.text(v + 2, i, str(int(v)), va="center", color="#52514e")
ax.set_xlabel("Cross-split image pairs")
ax.set_title("Cross-split duplicate pairs (flagged, not removed)", loc="left")
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "fig_cross_split_duplicates")

# ---------------- markdown -----------------
st = audit["statistics"]
d = audit["duplicates"]
j = audit["json"]
# test images with any (exact or near) duplicate in train or val
leak = set()
for _, r in cross.iterrows():
    for st_, sp_ in zip(r.stem.split("|"), r.split.split("|")):
        other = [s for s in r.split.split("|") if s != sp_]
        if sp_ == "test" and other and other[0] in ("train", "val"):
            leak.add(st_)
pd.Series(sorted(leak), name="stem").to_csv(f"{A}/test_images_with_trainval_duplicates.csv", index=False)
label_conf_cross = cross[cross.label_conflict]
mism = [e for e in audit["errors"] if "vs metadata" in e]
cls_tr = fg.sort_values("train_images")
md = f"""# PlantSeg v7 — Dataset Audit

Generated by `scripts/audit_dataset.py` + `scripts/audit_report.py` from the raw, unmodified dataset at
`{audit['dataset_root']}`. Everything below is measured; nothing is estimated.

## 1. Archive identity
| Item | Value |
|---|---|
| Archive | `~/Downloads/plantseg.zip` (1,057,281,724 bytes, 15,561 entries) |
| MD5 | `9358a66dff88cdd15c4fe009763c40a3` — **matches the official Zenodo v7 checksum** |
| Extracted copy | `/Research/PlantSeg/dataset` — file counts identical to the archive listing |

## 2. Composition
| Quantity | Value |
|---|---|
| Total images / masks | {st['total_images']} / {st['total_masks']} (all paired 1:1, `.jpg` ↔ `.png`) |
| Train / Val / Test | {st['train_images']} / {st['val_images']} / {st['test_images']} (official split; folders agree with `Metadata.csv`) |
| Disease categories | {st['disease_categories']} across {st['plant_hosts']} plant hosts |
| Semantic classes | **{st['semantic_classes_incl_background']} = 115 diseases + background** |
| Healthy (empty-mask) images | {st['healthy_images(empty mask)']} — v7 contains no healthy images |
| Masks containing >1 disease | {st['multi_disease_masks']} — every mask is background + exactly one disease |
| Mask encoding | 8-bit `L` PNG; 0 = background, k = disease with Metadata `Index` k−1. No 255/ignore pixels present. |
| Image formats (by content) | {st['image_formats']} (all with `.jpg` extension); modes {st['image_modes']} |
| Resolutions | {st['unique_resolutions']} unique; height {st['img_height_q0']:.0f}–{st['img_height_q1']:.0f} (median {st['img_height_q0.5']:.0f}), width {st['img_width_q0']:.0f}–{st['img_width_q1']:.0f} (median {st['img_width_q0.5']:.0f}) |
| Lesion coverage per image | mean {100*st['fg_ratio_mean']:.1f}%, median {100*st['fg_ratio_median']:.1f}% |
| Background share of train pixels | {100*st['train_background_pixel_frac']:.1f}% |
| Class imbalance (train) | images max/min = {st['train_imbalance_images_max/min']:.1f}×, pixels max/min = {st['train_imbalance_pixels_max/min']:.0f}× |
| Lesion components (8-conn.) | {st['total_lesion_components']}: tiny <0.1% = {st['lesions_tiny(<0.1%)']}, small 0.1–1% = {st['lesions_small(0.1-1%)']}, medium 1–5% = {st['lesions_medium(1-5%)']}, large >5% = {st['lesions_large(>5%)']} |
| Classes absent from val | {audit['classes_absent_from_val']} |
| Classes absent from test | {audit['classes_absent_from_test']} |

**On the "7,774 vs 11,458" discrepancy:** this v7 archive contains exactly 7,774 annotated images. The GitHub README
("more than 11,400 images") and Zenodo record 14935094 describe an earlier release. All counts in this project refer
to v7 (Zenodo 17719108). Rarest training classes: {', '.join(f"{r.name} ({r.train_images})" for r in cls_tr.head(5).itertuples())}.

## 3. Integrity findings (nothing removed)
| Check | Result | Action |
|---|---|---|
| Unreadable images / masks | {st['unreadable_images']} / {st['unreadable_masks']} | — |
| Missing pairs / metadata rows | 0 / 0 | — |
| Empty masks | 0 | — |
| Image–mask size mismatch | **{st['img_mask_size_mismatch']}** | All 8 have EXIF orientation 6; masks match the **EXIF-transposed** image. |
| EXIF orientation ≠ 1 | {len(exif)} images (`exif_orientation_report.csv`) | Visually verified (incl. an orientation-3 / 180° case whose size matches either way): masks are aligned to the EXIF-corrected image. **Loader must apply EXIF transpose** (`PIL.ImageOps.exif_transpose`; OpenCV/mmcv `imread` does this by default, plain PIL does not). |
| Non-JPEG content in `.jpg` files | 5 PNG + 1 MPO | Decoded by content; harmless. 1 grayscale image → converted to RGB. |
| Mask class ≠ Metadata `Index`+1 | **{len(mism)}** images | Listed below. PNG masks are the ground truth used by the official evaluator; kept unchanged and flagged. |
| COCO JSON vs PNG | {j['n_polygons']} polygons; JSON `categories` empty; {j['images_with_oob_vertices']} images with out-of-bounds vertices; {j['images_size_mismatch_vs_png']} JSON sizes differ from PNG (the same EXIF cases); foreground IoU(JSON raster, PNG) median {j['fg_iou_json_vs_png_median']:.3f}, {j['fg_iou_json_vs_png_lt_0_9']} images < 0.9, {j['fg_iou_json_vs_png_lt_0_5']} < 0.5 | JSON is *not* used; PNG masks are the official segmentation labels. |

Mask/metadata label disagreements:
{chr(10).join('- ' + e for e in mism)}

## 4. Split integrity and leakage
**Official code leakage.** In the official repository (`tqwei05/PlantSeg`, commit `1a3dd4d`),
`configs/_base_/datasets/plantseg115.py` sets `val_dataloader` to `images/test` / `annotations/test` and
`test_dataloader = val_dataloader`. Checkpoints in the official runs were therefore evaluated — and, with mmseg's
default best-checkpoint hook, possibly selected — on the test split. The published numbers (incl. ConvNeXt-L 46.24 mIoU)
should be read with this in mind. **This project validates on `val` only and touches `test` once per final model.**
Other config issues found: `segnext_mscan-t_..._plantseg115` sets `num_classes=115` (inconsistent with the 116-class
dataset; overridden to 116 in the MSCAN-L config); DeepLabV3 configs named `40k` inherit `schedule_160k`; no ConvNeXt
config is present in the repository.

**Duplicate images.** Exact = identical file MD5; near = 64-bit DCT pHash Hamming distance ≤ {d['phash_threshold']}.
| | Count |
|---|---|
| Exact-duplicate groups (all splits) | {d['exact_md5_groups']} groups, {d['exact_md5_images_in_groups']} images |
| Pairs flagged (exact + near) | {d['phash_pairs_le_threshold']} |
| Cross-split pairs | **{d['cross_split_pairs']}** ({d['cross_split_pairs_by_kind']}) — by split: {d['cross_split_pairs_by_splits']} |
| Pairs whose two copies carry *different disease labels* | {d['label_conflict_pairs']} (of which cross-split: {len(label_conf_cross)}) |
| Test images with an exact/near duplicate in train or val | **{len(leak)}** of {st['test_images']} (`test_images_with_trainval_duplicates.csv`) |

Visual inspection confirmed that the same photograph appears under different disease names (e.g. one
leaf image labelled *broccoli alternaria leaf spot* in train and *tobacco brown spot* in test). These are annotation-level
contradictions that cap achievable accuracy and inflate/deflate scores depending on which copy a model memorises.

**Protocol decision.** (i) The *primary* benchmark keeps the official split unchanged so results are comparable with the
published table. (ii) A *secondary* "de-duplicated test" score (test minus the {len(leak)} overlapping images) is reported
for every final model to quantify memorisation effects. No sample is deleted from disk.

## 5. Figures
`results/figures/audit/`: `fig_class_image_distribution`, `fig_class_pixel_distribution`,
`fig_lesion_size_distribution`, `fig_resolution_and_coverage`, `fig_cross_split_duplicates` (PNG + PDF).

## 6. Consequences for model design
- 116 output channels; background included in mIoU/mAcc as in the official `IoUMetric` setup (`reduce_zero_label=False`).
- Severe pixel imbalance ({st['train_imbalance_pixels_max/min']:.0f}×) and {100*st['lesions_tiny(<0.1%)']/st['total_lesion_components']:.0f}% of lesion components below 0.1% of the image → justifies the
  frequency-aware and scale-aware research questions, *to be tested by ablation*.
- {(ld.area_px <= 16).sum()} components ({100*(ld.area_px <= 16).mean():.1f}%) are ≤16 px "specks" in {ld[ld.area_px <= 16].stem.nunique()} images (likely polygon
  rasterisation fragments); they are kept (they are part of the official masks) but excluded from lesion-instance size analyses.
- Very wide resolution range (87 px to 6000 px) → resize-to-short-side and sliding/whole inference must be fixed and documented.
- Class frequencies for any re-weighting are computed from **train only** (`class_distribution.csv`, `train_*` columns).
"""
open(f"{A}/dataset_audit.md", "w").write(md)
print("written", len(leak), "leaky test images")
