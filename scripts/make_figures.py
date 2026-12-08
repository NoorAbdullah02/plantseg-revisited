#!/usr/bin/env python
"""Paper figures + extra generalization/explainability analyses from SAVED results only (no new predictions).

Every block is independent and skipped (with a message) if its inputs are missing, so the script never aborts.
Outputs: results/figures/paper/*.png|pdf and results/tables/analysis_*.csv.

python scripts/make_figures.py [--test_dir results/final/test] [--main A1_clshead_s0_tta] [--base A0_baseline_s0_tta]
"""
import argparse
import glob
import json
import os
import re
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = "results/figures/paper"
TAB = "results/tables"
C = {"A0": "#8a8984", "A1": "#2a78d6", "A2": "#eb6834", "A3": "#1baf7a", "A4": "#eda100", "A5": "#e87ba4", "pub": "#e34948"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "savefig.dpi": 300,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
LABEL = {"A0": "A0 baseline", "A1": "A1 +image head", "A2": "A2 logit adj.", "A3": "A3 +size weight",
         "A4": "A4 +boundary weight", "A5": "A5 head+size"}


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{e}", bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


def block(fn):
    def w(*a, **k):
        try:
            fn(*a, **k)
        except Exception:
            print(f"SKIPPED {fn.__name__}:\n{traceback.format_exc(limit=2)}")
    return w


def key(run):
    return run[:2]


@block
def training_curves():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for d in sorted(glob.glob("experiments/A?_*_s0")):
        run = os.path.basename(d); k = key(run)
        recs = [json.loads(l) for l in open(f"{d}/train_log.jsonl") if '"split": "val"' in l]
        it = [r["iter"] for r in recs]
        axs[0].plot(it, [100 * r["single"]["mIoU"] for r in recs], color=C[k], lw=1.6, label=LABEL[k])
        axs[1].plot(it, [100 * r["single"]["mAcc"] for r in recs], color=C[k], lw=1.6, label=LABEL[k])
    for ax, m, t in ((axs[0], "mIoU", 46.24), (axs[1], "mAcc", 59.97)):
        ax.axhline(t, color=C["pub"], ls="--", lw=1); ax.set_xlabel("Iteration"); ax.set_ylabel(f"Val {m} (%)")
        ax.set_title(f"Validation {m} during training (single-scale)", loc="left")
    axs[1].legend(frameon=False, fontsize=7)
    save(fig, "fig_training_curves")


@block
def tradeoff():
    d = pd.read_csv(f"{TAB}/val_ranking.csv")
    d = d[(d.n_models == 1) & (d.fusion == "single") & (d.prior_t == 0)]
    d["k"] = d.runs.str[:2]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for k, g in d.groupby("k"):
        ax.scatter(g.mIoU, g.mAcc, s=np.where(g.ms, 46, 22), color=C.get(k, "#444"), label=LABEL.get(k, k), alpha=0.85)
    pt = pd.read_csv(f"{TAB}/val_ranking.csv"); pt = pt[(pt.prior_t > 0) & (pt.fusion == "single")]
    if len(pt):
        pt = pt.sort_values("prior_t")
        for ck, g in pt.groupby("runs"):
            ax.plot(g.mIoU, g.mAcc, color=C["A2"], lw=1, ls=":", marker="x", ms=4)
    ax.scatter([46.24], [59.97], marker="*", s=160, color=C["pub"], label="Published ConvNeXt-L (test)")
    ax.set_xlabel("Val mIoU (%)"); ax.set_ylabel("Val mAcc (%)")
    ax.set_title("mIoU vs mAcc on validation (large = multi-scale TTA; dotted = A2 prior sweep)", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_val_miou_macc_tradeoff")


def load_test(test_dir):
    out = {}
    for f in glob.glob(f"{test_dir}/*/metrics.json"):
        out[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    return out


@block
def pareto():
    """Pareto-efficient VAL configurations (no other configuration is >= in both mIoU and mAcc and > in one)."""
    d = pd.read_csv(f"{TAB}/val_ranking.csv")
    v = d[["mIoU", "mAcc"]].values
    eff = [not ((v[:, 0] >= a) & (v[:, 1] >= b) & ((v[:, 0] > a) | (v[:, 1] > b))).any() for a, b in v]
    d[eff].sort_values("mIoU").to_csv(f"{TAB}/analysis_val_pareto.csv", index=False)
    print("pareto points:", int(sum(eff)))


@block
def boundary(test_dir, main, base):
    a = pd.read_csv(f"{test_dir}/{main}/per_class.csv"); b = pd.read_csv(f"{test_dir}/{base}/per_class.csv")
    A = json.load(open(f"{test_dir}/{main}/metrics.json")); B = json.load(open(f"{test_dir}/{base}/metrics.json"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].bar([0, 1], [100 * B["mBF1"], 100 * A["mBF1"]], color=[C["A0"], C["A1"]], width=0.5)
    axs[0].bar([2.5, 3.5], [100 * B["mBoundaryIoU"], 100 * A["mBoundaryIoU"]], color=[C["A0"], C["A1"]], width=0.5)
    axs[0].set_xticks([0, 1, 2.5, 3.5]); axs[0].set_xticklabels(["BF1\nbaseline", "BF1\nproposed", "B-IoU\nbaseline", "B-IoU\nproposed"])
    axs[0].set_ylabel("%"); axs[0].set_title("Boundary quality (test)", loc="left"); axs[0].grid(axis="x", visible=False)
    ok = a.class_id > 0
    axs[1].scatter(100 * a.IoU[ok], 100 * a.BF1[ok], s=10, color=C["A1"], alpha=0.7)
    axs[1].set_xlabel("Class IoU (%)"); axs[1].set_ylabel("Class boundary F1 (%)")
    axs[1].set_title("Region vs boundary accuracy per class (proposed)", loc="left")
    save(fig, "fig_boundary")


@block
def ablation_bars(test_dir):
    T = load_test(test_dir)
    rows = [(n[:2], n.endswith("_tta"), 100 * r["mIoU"], 100 * r["mAcc"]) for n, r in T.items() if re.match(r"^A\d_.*_s0_", n)]
    if not rows:
        raise FileNotFoundError("no test results")
    d = pd.DataFrame(rows, columns=["k", "tta", "mIoU", "mAcc"]).sort_values("k")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, m, t in ((axs[0], "mIoU", 46.24), (axs[1], "mAcc", 59.97)):
        for j, tta in enumerate((False, True)):
            g = d[d.tta == tta]
            ax.bar(np.arange(len(g)) + (j - 0.5) * 0.38, g[m], 0.36, color=[C[k] for k in g.k],
                   alpha=0.55 if not tta else 1.0, label="TTA" if tta else "no TTA")
        ax.axhline(t, color=C["pub"], ls="--", lw=1, label="published")
        ax.set_xticks(range(len(d.k.unique()))); ax.set_xticklabels([LABEL[k] for k in sorted(d.k.unique())], rotation=20, fontsize=7)
        ax.set_ylabel(f"Test {m} (%)"); ax.set_ylim(max(0, d[m].min() - 8), d[m].max() + 3)
        ax.set_title(f"Ablation — test {m}", loc="left"); ax.grid(axis="x", visible=False)
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig_ablation_test")


@block
def per_class_and_host(test_dir, main, base):
    a = pd.read_csv(f"{test_dir}/{main}/per_class.csv"); b = pd.read_csv(f"{test_dir}/{base}/per_class.csv")
    cd = pd.read_csv("results/audit/class_distribution.csv")
    a["plant"] = cd.plant; a["IoU_base"] = b.IoU; a["Acc_base"] = b.Acc
    a = a[a.class_id > 0]
    a["dIoU"] = 100 * (a.IoU - a.IoU_base)
    a.to_csv(f"{TAB}/analysis_per_class_test.csv", index=False)
    s = a.sort_values("train_images")
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.bar(range(len(s)), s.dIoU, color=np.where(s.dIoU >= 0, C["A1"], C["A2"]), width=0.8)
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.name, rotation=90, fontsize=4.5)
    ax.set_ylabel("Δ IoU vs baseline (pt)")
    ax.set_title("Per-class test IoU change (proposed − baseline), classes sorted from rarest to most frequent", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_per_class_delta_iou")
    host = a.groupby("plant").agg(n_classes=("class_id", "size"), IoU=("IoU", "mean"), IoU_base=("IoU_base", "mean"),
                                  Acc=("Acc", "mean"), Acc_base=("Acc_base", "mean")).mul([1, 100, 100, 100, 100]).reset_index()
    host.sort_values("IoU").to_csv(f"{TAB}/analysis_per_host_test.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    h = host.sort_values("IoU")
    ax.bar(np.arange(len(h)) - 0.2, h.IoU_base, 0.4, color=C["A0"], label="baseline")
    ax.bar(np.arange(len(h)) + 0.2, h.IoU, 0.4, color=C["A1"], label="proposed")
    ax.set_xticks(range(len(h))); ax.set_xticklabels(h.plant, rotation=60, fontsize=7)
    ax.set_ylabel("Mean class IoU (%)"); ax.set_title("Generalization across plant hosts (test)", loc="left")
    ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    save(fig, "fig_per_host")


@block
def rare_and_size(test_dir, main, base):
    A = json.load(open(f"{test_dir}/{main}/metrics.json")); B = json.load(open(f"{test_dir}/{base}/metrics.json"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    groups = ["rare", "medium", "frequent"]
    for j, (r, k, lab) in enumerate(((B, "A0", "baseline"), (A, "A1", "proposed"))):
        axs[0].bar(np.arange(3) + (j - 0.5) * 0.38, [100 * r[f"mIoU_{g}"] for g in groups], 0.36, color=C[k], label=lab)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(["rare (bottom ⅓)", "medium", "frequent (top ⅓)"])
    axs[0].set_ylabel("Test mIoU (%)"); axs[0].set_title("Rare vs frequent classes", loc="left"); axs[0].legend(frameon=False)
    bins = ["tiny", "small", "medium", "large"]
    for j, (r, k, lab) in enumerate(((B, "A0", "baseline"), (A, "A1", "proposed"))):
        axs[1].bar(np.arange(4) + (j - 0.5) * 0.38, [100 * (r[f"lesion_recall_{b}"] or 0) for b in bins], 0.36, color=C[k], label=lab)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["tiny <0.1%", "small 0.1–1%", "medium 1–5%", "large >5%"])
    axs[1].set_ylabel("Lesion pixel recall, correct class (%)"); axs[1].set_title("Lesion-size analysis", loc="left")
    for ax in axs:
        ax.grid(axis="x", visible=False)
    save(fig, "fig_rare_and_lesion_size")
    pd.DataFrame([{**{"model": n}, **{k: r[k] for k in r if k.startswith(("mIoU_", "mAcc_", "lesion_", "n_lesions"))}}
                  for n, r in ((base, B), (main, A))]).to_csv(f"{TAB}/analysis_rare_size_test.csv", index=False)


@block
def confusions(test_dir, main):
    m = np.load(f"{test_dir}/{main}/confusion.npy").astype(float)
    names = pd.read_csv("results/audit/class_distribution.csv").name.values
    off = m[1:, 1:].copy(); np.fill_diagonal(off, 0)
    gt = m[1:, :].sum(1, keepdims=True)
    frac = off / np.maximum(gt, 1)
    idx = np.dstack(np.unravel_index(np.argsort(-frac.ravel())[:25], frac.shape))[0]
    rows = [dict(gt=names[i + 1], predicted_as=names[j + 1], frac_of_gt_pixels=round(frac[i, j], 4),
                 same_host=names[i + 1].split()[0] == names[j + 1].split()[0]) for i, j in idx]
    pd.DataFrame(rows).to_csv(f"{TAB}/analysis_top_confusions_test.csv", index=False)
    miss = m[1:, 0] / np.maximum(m[1:, :].sum(1), 1)
    pd.DataFrame(dict(cls=names[1:], frac_missed_as_background=miss)).sort_values("frac_missed_as_background", ascending=False) \
        .to_csv(f"{TAB}/analysis_missed_as_background_test.csv", index=False)
    print("top confusions written")


@block
def source_shift(test_dir, main, base):
    rows = []
    for n, lab in ((base, "baseline"), (main, "proposed")):
        pi = pd.read_csv(f"{test_dir}/{n}/per_image.csv")
        src = pi.stem.str.extract(r"_(bing|google|baidu)_", flags=re.I)[0].str.lower().fillna("other/unspecified")
        pi["source"] = src
        pi["disease_correct"] = pi.gt_class == pi.pred_major_class
        g = pi.groupby("source").agg(n=("stem", "size"), lesion_IoU=("fg_iou", "mean"), disease_acc=("disease_correct", "mean"))
        g["model"] = lab; rows.append(g.reset_index())
    d = pd.concat(rows); d.to_csv(f"{TAB}/analysis_source_shift_test.csv", index=False)
    print(d.round(3).to_string(index=False))


@block
def robustness():
    rb = pd.read_csv(f"{TAB}/test_robustness.csv")
    runs = sorted(rb.run.unique())
    cors = sorted(rb.corruption.unique())
    fig, axs = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
    for ax, c in zip(axs.ravel(), cors):
        for r in runs:
            g = rb[(rb.run == r) & (rb.corruption == c)].sort_values("severity")
            ax.plot(g.severity, g.mIoU, marker="o", color=C[key(r)], lw=1.8, label=LABEL[key(r)])
        ax.set_title(c.replace("_", " "), loc="left"); ax.set_xticks([1, 3, 5]); ax.set_xlabel("severity")
    axs[0, 0].set_ylabel("Test mIoU (%)"); axs[1, 0].set_ylabel("Test mIoU (%)"); axs[0, 0].legend(frameon=False, fontsize=7)
    save(fig, "fig_robustness")


@block
def efficiency(test_dir):
    T = load_test(test_dir)
    rows = [dict(run=n, tta=n.endswith("_tta"), latency_ms=r["latency_ms_mean"], params_M=r["n_params_M"],
                 peak_mem_gb=r["peak_mem_gb"], mIoU=100 * r["mIoU"]) for n, r in T.items() if re.match(r"^A\d_.*_s0_", n)]
    d = pd.DataFrame(rows); d.to_csv(f"{TAB}/analysis_efficiency_test.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    seen = set()
    for _, r in d.iterrows():
        k = key(r.run)
        marker = "o" if r.tta else "^"
        lab = LABEL[k] if k not in seen else None
        seen.add(k)
        ax.scatter(r.latency_ms, r.mIoU, s=max(30, r.params_M / 1.3), color=C[k], alpha=0.85, marker=marker,
                   edgecolors="white", linewidths=0.6, label=lab, zorder=3)
    ax.set_xscale("log"); ax.set_xlabel("Latency per image (ms, RTX 5070, log scale)"); ax.set_ylabel("Test mIoU (%)")
    ax.axhline(46.24, color=C["pub"], ls="--", lw=1.2, zorder=1, label="published ConvNeXt-L")
    ax.set_title("Accuracy vs inference cost (marker area ∝ parameter count)", loc="left")
    ax.set_ylim(top=ax.get_ylim()[1] + 4)
    from matplotlib.lines import Line2D
    model_handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=C[k], markersize=9, label=LABEL[k])
                     for k in ["A0", "A1", "A2", "A3", "A4", "A5"]]
    shape_handles = [Line2D([0], [0], marker="^", color="w", markerfacecolor="#52514e", markersize=9, label="single-scale"),
                     Line2D([0], [0], marker="o", color="w", markerfacecolor="#52514e", markersize=9, label="+ TTA"),
                     Line2D([0], [0], color=C["pub"], ls="--", lw=1.2, label="published ConvNeXt-L")]
    h1 = ax.legend(handles=model_handles, loc="lower right", frameon=False, fontsize=8, title="Model (color)", title_fontsize=8)
    ax.add_artist(h1)
    ax.legend(handles=shape_handles, loc="upper left", bbox_to_anchor=(0.0, -0.18), frameon=False, fontsize=8,
              title="Inference (shape) / reference (line)", title_fontsize=8, ncol=3)
    save(fig, "fig_efficiency")


@block
def cross_dataset():
    rows = []
    for f in sorted(glob.glob("results/final/cross/*/metrics.json")):
        r = json.load(open(f))
        rows.append(dict(model=os.path.basename(os.path.dirname(f)), **{k: r[k] for k in
                    ("lesion_IoU", "lesion_Dice", "precision", "recall", "lesion_BF1", "mean_image_IoU", "frac_pred_rice_disease")},
                         **{f"IoU_{k}": v for k, v in r["per_group_IoU"].items()}))
    d = pd.DataFrame(rows); d.to_csv(f"{TAB}/analysis_cross_dataset_riceseg.csv", index=False)
    print(d.round(3).to_string(index=False))



@block
def class_image_distribution_paper():
    """Paper version of the Stage-1 audit's class-image-distribution chart: same data, but with every 5th class
    name shown (115 labels at print width are illegible regardless of font size) and a larger, print-legible font."""
    cd = pd.read_csv("results/audit/class_distribution.csv")
    fg = cd[cd.class_id > 0].sort_values("train_images", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(fg)); bottom = np.zeros(len(fg))
    cols = {"train": C["A0"], "val": C["A3"], "test": C["A1"]}
    for s in ["train", "val", "test"]:
        ax.bar(x, fg[f"{s}_images"], bottom=bottom, color=cols[s], width=0.82, label=s, edgecolor="#fcfcfb", linewidth=0.3)
        bottom += fg[f"{s}_images"].values
    step = 5
    ax.set_xticks(x[::step])
    ax.set_xticklabels(fg.name[::step], rotation=90, fontsize=8)
    ax.set_xlim(-1, len(fg))
    ax.set_ylabel("Images per class")
    ax.set_title("Images per disease class, all 115 classes (every 5th class name shown; bars for all 115 are "
                 "drawn)", loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_class_distribution_paper")

@block
def dataset_composition():
    """Donut: background vs. lesion pixel share of the training split (a clean 2-way dominant split -- the one
    case in this paper where a pie/donut reads better than a bar, per the dataviz anti-patterns guide)."""
    cd = pd.read_csv("results/audit/class_distribution.csv")
    bg = cd.loc[0, "train_pixels"]; total = cd.train_pixels.sum(); les = total - bg
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    wedges, _ = ax.pie([bg, les], colors=["#c7c6c0", C["A1"]], startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.38, edgecolor="#fcfcfb", linewidth=2))
    ax.text(0, 0.06, f"{100*bg/total:.1f}%", ha="center", va="center", fontsize=22, weight="bold")
    ax.text(0, -0.14, "background", ha="center", va="center", fontsize=11, color="#52514e")
    ax.legend(wedges, [f"Background ({100*bg/total:.1f}%)", f"Lesion, all 115 diseases ({100*les/total:.1f}%)"],
             loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=9)
    ax.set_title("Training-pixel composition: background vs. disease", loc="left", fontsize=11)
    save(fig, "fig_pixel_composition")


@block
def image_source_bar():
    """Bar, not pie: the four source counts are close enough that angle comparison would be unreliable
    (dataviz anti-pattern: donut/pie for comparing close values)."""
    pi = pd.read_csv("results/final/test/A1_clshead_s0_tta/per_image.csv")
    import re as _re
    src = pi.stem.str.extract(r"_(bing|google|baidu)_", flags=_re.I)[0].str.capitalize().fillna("Other / unspecified")
    cnt = src.value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    cols = [C["A0"], C["A3"], C["A4"], C["A1"]]
    ax.barh(cnt.index, cnt.values, color=cols[:len(cnt)], height=0.6)
    for i, (k, v) in enumerate(cnt.items()):
        ax.text(v + 8, i, f"{v} ({100*v/cnt.sum():.0f}%)", va="center", fontsize=9)
    ax.set_xlabel("Test images"); ax.set_xlim(0, cnt.max() * 1.22)
    ax.set_title("Test-image provenance (from PlantSeg filename tags)", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_image_source")


@block
def confusion_bar(test_dir, main):
    d = pd.read_csv(f"{TAB}/analysis_top_confusions_test.csv").head(10).sort_values("frac_of_gt_pixels")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = [f"{r.gt}\n\u2192 {r.predicted_as}" for r in d.itertuples()]
    cols = [C["A2"] if r.same_host else C["A1"] for r in d.itertuples()]
    ax.barh(range(len(d)), 100 * d.frac_of_gt_pixels, color=cols, height=0.65)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("% of ground-truth pixels predicted as the other class")
    ax.set_title("Ten largest class confusions (test, proposed model)", loc="left", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C["A1"], label="different host"), Patch(color=C["A2"], label="same host")],
             loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_confusion_bar")


@block
def lesion_size_composition():
    ld = pd.read_csv("results/audit/lesion_size_distribution.csv")
    order = ["tiny(<0.1%)", "small(0.1-1%)", "medium(1-5%)", "large(>5%)"]
    cnt = ld.size_bin.value_counts().reindex(order)
    cols = [C["A4"], C["A3"], C["A0"], C["A1"]]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(["tiny\n<0.1%", "small\n0.1-1%", "medium\n1-5%", "large\n>5%"], cnt.values, color=cols, width=0.6)
    for b, v in zip(bars, cnt.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 400, f"{v:,}\n({100*v/cnt.sum():.0f}%)", ha="center", fontsize=9)
    ax.set_ylabel("Lesion components (8-connected)"); ax.set_ylim(0, cnt.max() * 1.22)
    ax.set_title("Lesion-size composition of the full dataset", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_lesion_size_composition")


@block
def healthy_leaf_study():
    """Part B step 7: zero-shot false-positive behaviour on PlantVillage healthy leaves (no ground-truth mask;
    these images are healthy by definition, so every metric here is an over-triggering rate)."""
    a0 = json.load(open(f"{TAB}/healthy_leaf_summary_A0.json"))
    a1 = json.load(open(f"{TAB}/healthy_leaf_summary_A1.json"))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axs[0]
    h0 = pd.DataFrame(a0["per_host"]).set_index("host")
    h1 = pd.DataFrame(a1["per_host"]).rename(columns={"<lambda_0>": "frac_over_1pct"}).set_index("host")
    hosts = sorted(set(h0.index) & set(h1.index), key=lambda h: -h1.loc[h, "mean"])
    x = np.arange(len(hosts))
    ax.bar(x - 0.2, [100 * h0.loc[h, "mean"] for h in hosts], width=0.4, color=C["A0"], label=LABEL["A0"])
    ax.bar(x + 0.2, [100 * h1.loc[h, "mean"] for h in hosts], width=0.4, color=C["A1"], label=LABEL["A1"])
    ax.set_xticks(x); ax.set_xticklabels(hosts, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Mean predicted lesion area (%)")
    ax.set_title("False-positive lesion area on healthy leaves", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    ax = axs[1]
    curve = pd.DataFrame(a1["abstention_curve"])
    ax.plot(100 * curve.coverage, 100 * curve.frac_over_1pct, marker="o", color=C["A1"], lw=1.8)
    ax.set_xlabel("Coverage: % of images kept, ranked by classifier confidence")
    ax.set_ylabel("% of kept images with >1% predicted lesion")
    ax.set_title("Selective prediction on healthy leaves (A1)", loc="left", fontsize=10)
    ax.invert_xaxis()
    save(fig, "fig_healthy_leaf_study")

    rows = [{k: v for k, v in a0.items() if k not in ("per_host", "abstention_curve", "ckpt")},
            {k: v for k, v in a1.items() if k not in ("per_host", "abstention_curve", "ckpt")}]
    pd.DataFrame(rows).to_csv(f"{TAB}/table_healthy_leaf_study.csv", index=False)


def _coarsen_reliability(diagram, n_coarse=10, min_frac=0.001):
    """Re-aggregate a fine-bin reliability diagram (results/tables/calibration_*.json) into n_coarse bins for a
    legible plot, weighting each coarse bin's accuracy/confidence by pixel (or image) count. Bins with fewer than
    `min_frac` of the total mass are dropped (NaN) rather than plotted: confidence concentrates near 1.0, so the
    low-confidence bins can hold a few hundred pixels out of hundreds of millions, and plotting their accuracy as
    a point estimate is noise, not signal."""
    d = pd.DataFrame(diagram)
    d["coarse"] = (d.bin_lo * n_coarse).astype(int).clip(0, n_coarse - 1)
    g = d.groupby("coarse").apply(lambda s: pd.Series(dict(
        n=s.n.sum(),
        accuracy=np.average(s.accuracy, weights=s.n) if s.n.sum() else 0,
        mean_confidence=np.average(s.mean_confidence, weights=s.n) if s.n.sum() else 0)), include_groups=False)
    g = g.reindex(range(n_coarse), fill_value=0)
    g.loc[g.n < min_frac * g.n.sum(), ["accuracy", "mean_confidence"]] = np.nan
    return g


@block
def calibration_study():
    """Part B step 8: pixel- and image-level calibration on VAL (deliberately not test; see
    scripts/calibration_study.py's docstring for why)."""
    a0 = json.load(open(f"{TAB}/calibration_A0.json"))
    a1 = json.load(open(f"{TAB}/calibration_A1.json"))

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.6))

    ax = axs[0]
    for tag, d, color in (("A0", a0, C["A0"]), ("A1", a1, C["A1"])):
        g = _coarsen_reliability(d["pixel"]["reliability_diagram"])
        ax.plot(g.mean_confidence, g.accuracy, marker="o", color=color, lw=1.8,
                label=f"{tag} (pixel, ECE={d['pixel']['ece']:.3f})")
    gi = _coarsen_reliability(a1["image"]["reliability_diagram"])
    ax.plot(gi.mean_confidence, gi.accuracy, marker="s", color=C["A2"], lw=1.8, ls="--",
            label=f"A1 (image, ECE={a1['image']['ece']:.3f})")
    ax.plot([0, 1], [0, 1], color="#bdbcb6", lw=1, ls=":")
    ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Accuracy")
    ax.set_title("Reliability diagram (VAL)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="lower right")

    ax = axs[1]
    for tag, d, color in (("A0", a0, C["A0"]), ("A1", a1, C["A1"])):
        cu = pd.DataFrame(d["pixel"]["coverage_curve"])
        ax.plot(100 * cu.coverage, 100 * cu.accuracy, marker="o", color=color, lw=1.8, label=tag)
    ax.set_xlabel("Coverage: % of pixels kept, most confident first")
    ax.set_ylabel("Accuracy among kept pixels (%)")
    ax.set_title("Pixel selective prediction", loc="left", fontsize=10)
    ax.invert_xaxis(); ax.legend(frameon=False, fontsize=8)

    ax = axs[2]
    cu = pd.DataFrame(a1["image"]["coverage_curve"])
    ax.plot(100 * cu.coverage, 100 * cu.accuracy, marker="o", color=C["A1"], lw=1.8)
    ax.axhline(100 * a1["image"]["overall_accuracy"], color="#bdbcb6", lw=1, ls=":")
    ax.set_xlabel("Coverage: % of images kept, most confident first")
    ax.set_ylabel("Image disease accuracy among kept images (%)")
    ax.set_title("Image selective prediction (A1)", loc="left", fontsize=10)
    ax.invert_xaxis()
    save(fig, "fig_calibration")

    rows = []
    for tag, d in (("A0", a0), ("A1", a1)):
        rows.append(dict(tag=tag, level="pixel", ece=d["pixel"]["ece"], n=d["pixel"]["n_total"]))
    rows.append(dict(tag="A1", level="image", ece=a1["image"]["ece"], n=a1["image"]["n_total"],
                      overall_accuracy=a1["image"]["overall_accuracy"]))
    pd.DataFrame(rows).to_csv(f"{TAB}/table_calibration.csv", index=False)


@block
def severity_grading():
    """Part B step 9: severity-bin agreement, post-hoc from the locked test predictions (no new inference)."""
    a0 = json.load(open(f"{TAB}/severity_grading_A0.json"))
    a1 = json.load(open(f"{TAB}/severity_grading_A1.json"))

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, tag, d in zip(axs, ("A0", "A1"), (a0, a1)):
        cm = pd.read_csv(f"{TAB}/severity_confusion_{tag}.csv", index_col=0).reindex(
            index=d["bin_labels"], columns=d["bin_labels"], fill_value=0)
        row_norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        im = ax.imshow(row_norm.values, cmap="Blues", vmin=0, vmax=1)
        for r in range(len(d["bin_labels"])):
            for c in range(len(d["bin_labels"])):
                v = cm.values[r, c]
                if v:
                    ax.text(c, r, str(v), ha="center", va="center",
                            fontsize=8, color="white" if row_norm.values[r, c] > 0.5 else "#2b2a27")
        ax.set_xticks(range(len(d["bin_labels"]))); ax.set_xticklabels(d["bin_labels"], fontsize=8)
        ax.set_yticks(range(len(d["bin_labels"]))); ax.set_yticklabels(d["bin_labels"], fontsize=8)
        ax.set_xlabel("Predicted severity"); ax.set_ylabel("Ground-truth severity")
        ax.set_title(f"{LABEL[tag]}\nweighted $\\kappa$={d['quadratic_weighted_kappa']:.2f}, "
                     f"±1-bin={100 * d['within_1_bin_agreement']:.1f}%", loc="left", fontsize=9)
        ax.grid(False)
    save(fig, "fig_severity_grading")

    rows = [{k: v for k, v in d.items() if k not in ("bin_labels", "gt_bin_counts", "pred_bin_counts")}
            for d in (a0, a1)]
    pd.DataFrame(rows).to_csv(f"{TAB}/table_severity_grading.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", default="results/final/test")
    ap.add_argument("--main", default="A1_clshead_s0_tta")
    ap.add_argument("--base", default="A0_baseline_s0_tta")
    a = ap.parse_args()
    os.makedirs(TAB, exist_ok=True)
    training_curves(); tradeoff(); pareto(); ablation_bars(a.test_dir)
    boundary(a.test_dir, a.main, a.base)
    class_image_distribution_paper()
    dataset_composition(); image_source_bar(); lesion_size_composition(); confusion_bar(a.test_dir, a.main)
    per_class_and_host(a.test_dir, a.main, a.base); rare_and_size(a.test_dir, a.main, a.base)
    confusions(a.test_dir, a.main); source_shift(a.test_dir, a.main, a.base)
    robustness(); efficiency(a.test_dir); cross_dataset(); healthy_leaf_study(); calibration_study()
    severity_grading()


if __name__ == "__main__":
    main()
