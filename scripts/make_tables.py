#!/usr/bin/env python
"""Assemble paper Tables I–IX (markdown) from saved results. Every number carries its provenance:
[pub] published in a source, [ours-val] our validation, [ours-test] our locked test evaluation.
Missing inputs produce a clearly marked placeholder row ("not available"), never an estimate.
"""
import glob
import json
import os

import pandas as pd

out = []
add = out.append


def f2(x):
    return "n/a" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.2f}"


def section(title):
    add(f"\n## {title}\n")


# Table I
section("Table I — Related work on PlantSeg multiclass segmentation [pub]")
add(open("docs/literature_table.md").read().split("## A.")[1].split("## C.")[0].strip() if os.path.exists("docs/literature_table.md") else "not available")

# Table II
section("Table II — PlantSeg v7 dataset statistics [measured, results/audit]")
try:
    st = pd.read_csv("results/audit/dataset_statistics.csv")
    keep = ["total_images", "train_images", "val_images", "test_images", "disease_categories", "plant_hosts",
            "semantic_classes_incl_background", "unique_resolutions", "train_background_pixel_frac",
            "train_imbalance_pixels_max/min", "total_lesion_components"]
    add(st[st.statistic.isin(keep)][["statistic", "value"]].to_markdown(index=False))
    add("\nTest images with exact/near duplicates in train/val: 230 / 1,561 (results/audit/test_images_with_trainval_duplicates.csv).")
except Exception as e:
    add(f"not available ({e})")

T = {}
for f in glob.glob("results/final/test/*/metrics.json"):
    T[os.path.basename(os.path.dirname(f))] = json.load(open(f))


def trow(name, label):
    r = T.get(name)
    if r is None:
        return f"| {label} | not available | | | | |"
    return (f"| {label} | {100*r['mIoU']:.2f} | {100*r['mAcc']:.2f} | {f2(100*r.get('dedup_mIoU', float('nan')))} | "
            f"{f2(100*r.get('dedup_mAcc', float('nan')))} | {r['latency_ms_mean']:.0f} |")


section("Table III/IV — Main comparison on the official PlantSeg v7 test split")
add("| Model | mIoU | mAcc | mIoU (de-dup test) | mAcc (de-dup test) | latency ms |")
add("|---|---:|---:|---:|---:|---:|")
add("| ConvNeXt-L UPerNet, Wei et al. 2026 [pub; checkpoint selected on test by the official config] | 46.24 | 59.97 | – | – | – |")
add("| SegNeXt MSCAN-L, Wei et al. 2026 [pub] | 44.52 | 59.95 | – | – | – |")
for n, l in [("A0_baseline_s0_plain", "A0 ConvNeXt-L UPerNet, reproduced, no TTA [ours-test]"),
             ("A0_baseline_s0_tta", "A0 + official multi-scale/flip TTA [ours-test]"),
             ("A1_clshead_s0_plain", "**Proposed (A1), no TTA** [ours-test]"),
             ("A1_clshead_s0_tta", "**Proposed (A1) + TTA** [ours-test]"),
             ("ENSEMBLE_tta", "Ensemble (val-selected) [ours-test]"),
             ("B1_segformer_b5_s0_plain", "SegFormer MiT-B5, our protocol, no TTA [ours-test] (published 26.28/39.57)"),
             ("B2_convnext_base_s0_plain", "UPerNet ConvNeXt-B, our protocol, no TTA [ours-test] (published 40.69/52.72)"),
             ("B3_convnext_base_clshead_s0_plain", "ConvNeXt-B + image head (A1 on another backbone), no TTA [ours-test]"),
             ("B2_convnext_base_s0_tta", "UPerNet ConvNeXt-B + TTA [ours-test]"),
             ("B3_convnext_base_clshead_s0_tta", "ConvNeXt-B + image head + TTA [ours-test]")]:
    add(trow(n, l))

section("Table V — Ablation (single seed; test, with and without TTA) [ours-test]")
add("| Run | mIoU (no TTA) | mAcc (no TTA) | mIoU (TTA) | mAcc (TTA) |")
add("|---|---:|---:|---:|---:|")
for run, lab in [("A0_baseline_s0", "A0 baseline"), ("A1_clshead_s0", "A1 + image-level head"), ("A2_logitadj_s0", "A2 + logit adjustment"),
                 ("A3_sizeweight_s0", "A3 + lesion-size weights"), ("A4_boundaryweight_s0", "A4 + boundary weights"),
                 ("A5_clshead_sizeweight_s0", "A5 = A1 + A3")]:
    p, t = T.get(f"{run}_plain"), T.get(f"{run}_tta")
    add(f"| {lab} | {f2(100*p['mIoU']) if p else 'n/a'} | {f2(100*p['mAcc']) if p else 'n/a'} | "
        f"{f2(100*t['mIoU']) if t else 'n/a'} | {f2(100*t['mAcc']) if t else 'n/a'} |")

try:
    s = pd.read_csv("results/tables/test_seed_summary.csv")
    n_main = int(s.loc[s.family.isin(["A0_baseline", "A1_clshead"]), "n_seeds"].max())
except Exception:
    n_main = 3
section(f"Table VI — Multi-seed ({n_main} seeds) mean ± std, 95% CI half-width [ours-test]")
try:
    add(s.round(2).to_markdown(index=False))
except Exception as e:
    add(f"not available ({e})")
for m in ("tta", "plain"):
    p = f"results/statistics/test_A0_vs_A1_{m}.json"
    if os.path.exists(p):
        b = json.load(open(p))
        add(f"\nPaired image-level bootstrap ({m}, {b['n_boot']} resamples, {b['n_images']} test images): "
            f"ΔmIoU = {100*b['d_mIoU']:.2f} [95% CI {100*b['d_mIoU_ci95'][0]:.2f}, {100*b['d_mIoU_ci95'][1]:.2f}], "
            f"ΔmAcc = {100*b['d_mAcc']:.2f} [95% CI {100*b['d_mAcc_ci95'][0]:.2f}, {100*b['d_mAcc_ci95'][1]:.2f}], "
            f"P(both improve) = {b['p_both_improve']:.3f}.")

section("Table VII — Rare-class and lesion-size analysis [ours-test]")
try:
    add(pd.read_csv("results/tables/analysis_rare_size_test.csv").round(4).T.to_markdown())
except Exception as e:
    add(f"not available ({e})")

section("Table VIII — Robustness (test, single-scale + flip, mIoU) and cross-dataset (RiceSeg, binary, zero-shot)")
try:
    rb = pd.read_csv("results/tables/test_robustness.csv")
    add(rb.pivot_table(index=["corruption", "severity"], columns="run", values="mIoU").round(2).to_markdown())
except Exception as e:
    add(f"robustness not available ({e})")
try:
    add("\n" + pd.read_csv("results/tables/analysis_cross_dataset_riceseg.csv").round(4).to_markdown(index=False))
except Exception as e:
    add(f"cross-dataset not available ({e})")

section("Table IX — Efficiency (RTX 5070, BF16)")
try:
    fl = pd.DataFrame(json.load(open("results/tables/flops.json")))
    add(fl.to_markdown(index=False))
    add("\nNote: the published table lists ConvNeXt-L with 121M params; a standard UPerNet ConvNeXt-L has ~235M (ours, A0 included). "
        "Our A0 uses the same architecture as our proposed model, so gains are not due to model size.")
except Exception as e:
    add(f"FLOPs not available ({e})")
try:
    add("\n" + pd.read_csv("results/tables/analysis_efficiency_test.csv").round(2).to_markdown(index=False))
except Exception:
    pass

section("Table X — Host-merged taxonomy and identity ceiling (post-hoc, locked predictions) [ours-test]")
try:
    add(open("results/tables/table_identity_ceiling.md").read().strip())
    add("\nIdentity ceiling: the model's own lesion mask with every predicted lesion pixel given the ground-truth "
        "image disease (valid because each PlantSeg mask contains exactly one disease). Host-merged: the 116 labels "
        "merged into 71 by removing the host from the class name. Rows are the single validation-selected run; "
        "three-seed means are in results/tables/analysis_ceiling_taxonomy_seeds.csv.")
except Exception as e:
    add(f"not available ({e})")

os.makedirs("results/tables", exist_ok=True)
open("results/tables/paper_tables.md", "w").write("# Paper tables (auto-generated; provenance in brackets)\n" + "\n".join(out) + "\n")
print("written results/tables/paper_tables.md")
