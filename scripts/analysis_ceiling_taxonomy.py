#!/usr/bin/env python
"""Two analyses computed from SAVED test outputs only: no new inference, no new test evaluation.

Why these two
-------------
The paper's central claim is that the remaining error on PlantSeg is dominated by *disease identity*
rather than lesion localisation, and that a large part of that identity error is host attribution
(the same pathogen on a related host plant). Both statements can be quantified exactly from the
confusion matrices and per-image statistics that the single locked test evaluation already produced:

1. **Identity ceiling.** Keep each model's own foreground (lesion vs background) mask, but give it a
   perfect image-level disease label, i.e. relabel every predicted lesion pixel with the ground-truth
   image disease. Because every PlantSeg mask contains exactly one disease, the per-image IoU of the
   disease class under this oracle is exactly the binary lesion IoU, and the dataset-level per-class
   IoU is that image's lesion intersection over (GT lesion + predicted lesion - intersection). The
   resulting mIoU/mAcc is an upper bound on what any *naming* fix could achieve for that mask, so
   (ceiling - actual) is the part of the remaining error that is disease identity rather than outline.

2. **Taxonomy-merged metrics.** PlantSeg labels are ``<host> <disease>``; 116 classes collapse to 71
   when the same disease name on different hosts is merged (115 disease classes -> 70 disease names, + background).
   Merging
   labels in the confusion matrix and recomputing mIoU/mAcc measures how much of the score is spent on
   host attribution specifically. The difference between the official and merged scores is the
   "host-attribution tax"; the difference between the merged score and the identity ceiling is the
   disease-discrimination penalty that remains once host labels are not distinguished.

Both are post-hoc re-analyses of already-locked predictions; nothing here reads the test images.

Usage: python scripts/analysis_ceiling_taxonomy.py [--test_dir results/final/test]
Outputs: results/tables/analysis_ceiling_taxonomy.csv, results/figures/paper/fig_identity_ceiling.pdf|png
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAB = "results/tables"
FIG = "results/figures/paper"
NCLS = 116
BG = "__background__"


# --------------------------------------------------------------------------------------- helpers
def class_table(path="results/audit/class_distribution.csv"):
    """class_id -> (name, host, disease-name-without-host)."""
    cd = pd.read_csv(path)
    cd["disease"] = [
        BG if p == "-" else n.replace(p.lower() + " ", "", 1)
        for n, p in zip(cd["name"], cd["plant"])
    ]
    assert len(cd) == NCLS, f"expected {NCLS} classes, got {len(cd)}"
    return cd


def cm_metrics(cm):
    """mIoU / mAcc (%) from a [GT, pred] confusion matrix, matching the paper's IoU metric:
    dataset-level accumulation, background included, classes with no GT and no pred excluded."""
    tp = np.diag(cm).astype(np.float64)
    gt = cm.sum(1).astype(np.float64)
    pr = cm.sum(0).astype(np.float64)
    keep = (gt + pr) > 0
    with_gt = gt > 0
    return (100 * (tp[keep] / (gt[keep] + pr[keep] - tp[keep])).mean(),
            100 * (tp[with_gt] / gt[with_gt]).mean())


def merge_cm(cm, cd):
    """Merge the 116 label classes into host-merged disease classes."""
    mapping = {i: cd["disease"].iloc[i] for i in range(NCLS)}
    keys = [BG] + sorted(k for k in set(mapping.values()) if k != BG)
    idx = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(keys), len(keys)), dtype=np.float64)
    for i in range(NCLS):
        ri = idx[mapping[i]]
        row = cm[i]
        nz = np.nonzero(row)[0]
        for j in nz:
            out[ri, idx[mapping[j]]] += row[j]
    return out, len(keys)


def identity_ceiling(per_image_csv):
    """Per-class confusion counts for "perfect disease naming, model's own lesion mask".

    per_image.csv stores, per image, the GT class, and `stats` = {class: [intersection, pred_px, gt_px]}.
    The image disease class is `gt_class`; the image's total pixel count is the sum of the gt counts over
    classes (background + the single disease). With one disease per image, the foreground intersection
    J is recovered from the stored binary lesion IoU, and the oracle labels every predicted lesion pixel
    with the GT disease, so that class's TP is J.
    """
    pi = pd.read_csv(per_image_csv)
    o_tp = np.zeros(NCLS)
    o_fp = np.zeros(NCLS)
    o_gt = np.zeros(NCLS)
    a_tp = np.zeros(NCLS)
    a_fp = np.zeros(NCLS)
    a_gt = np.zeros(NCLS)
    for stats, g, fg_iou in zip(pi["stats"], pi["gt_class"].astype(int), pi["fg_iou"].astype(float)):
        st = {int(k): v for k, v in json.loads(stats).items()}
        total = sum(v[2] for v in st.values())  # GT pixel count = image area
        bg0 = st.get(0, [0, 0, 0])
        gt_fg = total - bg0[2]
        pred_fg = total - bg0[1]
        j = fg_iou * (gt_fg + pred_fg) / (1.0 + fg_iou) if fg_iou > 0 else 0.0
        # actual (as evaluated)
        for k, v in st.items():
            a_tp[k] += v[0]
            a_fp[k] += v[1] - v[0]
            a_gt[k] += v[2]
        # identity oracle: background unchanged, every predicted lesion pixel takes the image disease
        o_tp[0] += bg0[0]
        o_fp[0] += bg0[1] - bg0[0]
        o_gt[0] += bg0[2]
        o_tp[g] += j
        o_fp[g] += pred_fg - j
        o_gt[g] += gt_fg
    def m(tp, fp, gt):
        keep = (gt + fp) > 0  # a class counts towards mIoU if it has GT or predicted pixels
        with_gt = gt > 0      # mAcc averages over classes that have GT pixels (official convention)
        return (100 * (tp[keep] / (gt[keep] + fp[keep])).mean(),
                100 * (tp[with_gt] / gt[with_gt]).mean())
    return m(a_tp, a_fp, a_gt), m(o_tp, o_fp, o_gt)


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", default="results/final/test")
    ap.add_argument("--main", default="A1_clshead_s0")
    ap.add_argument("--base", default="A0_baseline_s0")
    args = ap.parse_args()

    cd = class_table()
    n_merged = len([k for k in cd["disease"].unique() if k != BG])
    print(f"taxonomy: {NCLS} label classes -> {n_merged + 1} merged classes ({n_merged} disease names + background)")

    rows = []
    for d in sorted(glob.glob(os.path.join(args.test_dir, "*"))):
        run = os.path.basename(d)
        cmf = os.path.join(d, "confusion.npy")
        pif = os.path.join(d, "per_image.csv")
        mf = os.path.join(d, "metrics.json")
        if not (os.path.exists(cmf) and os.path.exists(pif) and os.path.exists(mf)):
            continue
        cm = np.load(cmf)
        rep = json.load(open(mf))
        m_iou, m_acc = cm_metrics(cm)
        merged_cm, n_m = merge_cm(cm, cd)
        g_iou, g_acc = cm_metrics(merged_cm)
        (a_iou, a_acc), (c_iou, c_acc) = identity_ceiling(pif)
        # sanity: the reconstruction from per_image.csv must reproduce the stored metrics
        ok = abs(a_iou - 100 * rep["mIoU"]) < 0.05 and abs(a_acc - 100 * rep["mAcc"]) < 0.05
        ok &= abs(m_iou - 100 * rep["mIoU"]) < 0.05
        rows.append(dict(run=run, recon_ok=bool(ok),
                         mIoU=m_iou, mAcc=m_acc,
                         merged_classes=n_m, mIoU_merged=g_iou, mAcc_merged=g_acc,
                         host_tax_iou=g_iou - m_iou, host_tax_acc=g_acc - m_acc,
                         ceiling_mIoU=c_iou, ceiling_mAcc=c_acc,
                         identity_gap_iou=c_iou - m_iou, identity_gap_acc=c_acc - m_acc,
                         ceiling_closed_pct=100 * (m_iou - 0) / c_iou))
        if not ok:
            print(f"  WARNING {run}: reconstruction mismatch "
                  f"(recon {a_iou:.2f}/{a_acc:.2f} vs stored {100*rep['mIoU']:.2f}/{100*rep['mAcc']:.2f})")
            rows[-1]["recon_ok"] = False

    df = pd.DataFrame(rows)
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(f"{TAB}/analysis_ceiling_taxonomy.csv", index=False)
    print(df.round(2).to_string(index=False))

    # markdown for the paper
    main_rows = [args.base + "_plain", args.base + "_tta", args.main + "_plain", args.main + "_tta"]
    label = {args.base + "_plain": "A0 baseline, no TTA", args.base + "_tta": "A0 baseline, TTA",
             args.main + "_plain": "A1 proposed, no TTA", args.main + "_tta": "A1 proposed, TTA"}
    md = ["| Model | mIoU | host-merged mIoU | identity ceiling mIoU | mAcc | host-merged mAcc | identity ceiling mAcc |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in main_rows:
        row = df[df.run == r]
        if row.empty:
            continue
        r = row.iloc[0]
        md.append(f"| {label[r.run]} | {r.mIoU:.2f} | {r.mIoU_merged:.2f} | {r.ceiling_mIoU:.2f} | "
                  f"{r.mAcc:.2f} | {r.mAcc_merged:.2f} | {r.ceiling_mAcc:.2f} |")
    print("\n" + "\n".join(md))
    with open(f"{TAB}/table_identity_ceiling.md", "w") as fh:
        fh.write("\n".join(md) + "\n")

    # three-seed means (mean over the seeds of each single run's metric, matching Table VI)
    seed_rows = []
    fam_base = {args.base: args.base[:-3] if args.base.endswith("_s0") else args.base,
                args.main: args.main[:-3] if args.main.endswith("_s0") else args.main}
    for fam, lab in ((args.base, "A0 baseline"), (args.main, "A1 proposed")):
        fam = fam_base[fam]
        for mode in ("plain", "tta"):
            sub = df[df.run.str.startswith(fam + "_seed") | (df.run == f"{fam}_s0_{mode}")]
            sub = sub[sub.run.str.endswith("_" + mode)]
            if len(sub) < 2:
                continue
            seed_rows.append(dict(family=lab, mode=mode, n_seeds=len(sub),
                                  mIoU=sub.mIoU.mean(), mIoU_merged=sub.mIoU_merged.mean(),
                                  ceiling_mIoU=sub.ceiling_mIoU.mean(),
                                  mAcc=sub.mAcc.mean(), mAcc_merged=sub.mAcc_merged.mean(),
                                  ceiling_mAcc=sub.ceiling_mAcc.mean()))
    if seed_rows:
        sd = pd.DataFrame(seed_rows)
        print("\nthree-seed means:\n" + sd.round(2).to_string(index=False))
        sd.to_csv(f"{TAB}/analysis_ceiling_taxonomy_seeds.csv", index=False)

    # figure
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "savefig.dpi": 300, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    sub = df[df.run.isin(main_rows)].set_index("run")
    order = [r for r in main_rows if r in sub.index]
    names = [label[r] for r in order]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2))
    y = np.arange(len(order))
    h = 0.26
    cols = ["#2a78d6", "#8ecae6", "#8a8984"]
    for ax, base_col, merged_col, ceil_col, title in (
            (axs[0], "mIoU", "mIoU_merged", "ceiling_mIoU", "mIoU (%)"),
            (axs[1], "mAcc", "mAcc_merged", "ceiling_mAcc", "mAcc (%)")):
        for k, (c, lab) in enumerate(zip([base_col, merged_col, ceil_col],
                                         ["as evaluated", "host-merged labels", "identity ceiling"])):
            vals = sub.loc[order, c].values
            ax.barh(y + (k - 1) * h, vals, height=h * 0.92, color=cols[k], label=lab,
                    edgecolor="white", linewidth=0.4)
            for yi, v in zip(y + (k - 1) * h, vals):
                ax.text(v + 0.6, yi, f"{v:.1f}", va="center", fontsize=7, color="#333333")
        ax.set_yticks(y)
        ax.set_yticklabels(names if ax is axs[0] else [""] * len(names))
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 88)
        ax.grid(axis="y", visible=False)
    handles, labs = axs[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for e in ("png", "pdf"):
        fig.savefig(f"{FIG}/fig_identity_ceiling.{e}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure fig_identity_ceiling + {TAB}/analysis_ceiling_taxonomy.csv")


if __name__ == "__main__":
    main()
