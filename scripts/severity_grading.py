#!/usr/bin/env python
"""Part B step 9 (docs/SUBMISSION_READINESS.md): severity grading from the predicted mask.

Post-hoc re-analysis of the locked test predictions, no new inference (same pattern as the host-merged and ceiling
analyses in scripts/analysis_ceiling_taxonomy.py): bins each image's total lesion area (predicted and
ground-truth, summed over every disease class) into the same four size bins already used for the lesion-size
distribution in the paper (tiny <0.1%, small 0.1-1%, medium 1-5%, large >5% of the leaf), then reports whether the
predicted severity bin matches the ground-truth one. Turns the segmentation output into a severity-staging claim
without touching the benchmark metric or the test set a second time: every number here is already inside
results/final/test/*/per_image.csv's `stats` column (per-class [intersection, pred_count, gt_count] from the
single locked test evaluation).

python scripts/severity_grading.py --run A1_clshead_s0_tta --tag A1
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BINS = [(0, 0.001, "tiny"), (0.001, 0.01, "small"), (0.01, 0.05, "medium"), (0.05, 1.01, "large")]
LABELS = [b[2] for b in BINS]


def to_bin(frac):
    for i, (lo, hi, _) in enumerate(BINS):
        if lo <= frac < hi:
            return i
    return len(BINS) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="e.g. A1_clshead_s0_tta (dir under --test_dir)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--test_dir", default="results/final/test")
    ap.add_argument("--out_dir", default="results/tables")
    ap.add_argument("--dedup", action="store_true", default=True)
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.test_dir, a.run, "per_image.csv"))
    if a.dedup and "dedup_excluded" in df.columns:
        df = df[~df.dedup_excluded]

    gt_frac, pred_frac = [], []
    for s in df.stats:
        d = json.loads(s)
        total = sum(v[2] for v in d.values())
        gt_les = sum(v[2] for k, v in d.items() if k != "0")
        pred_les = sum(v[1] for k, v in d.items() if k != "0")
        gt_frac.append(gt_les / total)
        pred_frac.append(pred_les / total)
    gt_frac, pred_frac = np.array(gt_frac), np.array(pred_frac)
    gt_bin = np.array([to_bin(f) for f in gt_frac])
    pred_bin = np.array([to_bin(f) for f in pred_frac])

    exact = float((gt_bin == pred_bin).mean())
    within1 = float((np.abs(gt_bin - pred_bin) <= 1).mean())
    kappa_quad = float(cohen_kappa_score(gt_bin, pred_bin, weights="quadratic"))
    kappa_lin = float(cohen_kappa_score(gt_bin, pred_bin, weights="linear"))
    kappa_unweighted = float(cohen_kappa_score(gt_bin, pred_bin))

    confusion = pd.crosstab(pd.Series(gt_bin, name="gt").map(dict(enumerate(LABELS))),
                             pd.Series(pred_bin, name="pred").map(dict(enumerate(LABELS))),
                             dropna=False).reindex(index=LABELS, columns=LABELS, fill_value=0)

    out = dict(tag=a.tag, run=a.run, n_images=len(df), bin_labels=LABELS,
               exact_agreement=exact, within_1_bin_agreement=within1,
               quadratic_weighted_kappa=kappa_quad, linear_weighted_kappa=kappa_lin,
               unweighted_kappa=kappa_unweighted,
               gt_bin_counts=np.bincount(gt_bin, minlength=len(BINS)).tolist(),
               pred_bin_counts=np.bincount(pred_bin, minlength=len(BINS)).tolist())

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, f"severity_grading_{a.tag}.json"), "w"), indent=2)
    confusion.to_csv(os.path.join(a.out_dir, f"severity_confusion_{a.tag}.csv"))
    print(json.dumps(out, indent=2))
    print(confusion)


if __name__ == "__main__":
    main()
