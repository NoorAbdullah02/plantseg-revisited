#!/usr/bin/env python
"""Paired image-level bootstrap for dataset-level mIoU / mAcc differences between two evaluated models.

Images (not pixels) are the resampling unit, so within-image pixel correlation is respected. Both eval dirs must be
on the same split and image set (per_image.csv from src/evaluation/evaluate.py).

python scripts/bootstrap_compare.py results/eval/A results/eval/B --n 2000 --out results/statistics/A_vs_B.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

C = 116


def per_image_arrays(d):
    pi = pd.read_csv(os.path.join(d, "per_image.csv")).sort_values("stem").reset_index(drop=True)
    I = np.zeros((len(pi), C)); P = np.zeros((len(pi), C)); G = np.zeros((len(pi), C))
    for i, s in enumerate(pi.stats):
        for c, (inter, pr, gt) in json.loads(s).items():
            I[i, int(c)], P[i, int(c)], G[i, int(c)] = inter, pr, gt
    return pi.stem.values, I, P, G


def metrics(I, P, G):
    i, p, g = I.sum(0), P.sum(0), G.sum(0)
    u = p + g - i
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(u > 0, i / u, np.nan); acc = np.where(g > 0, i / g, np.nan)
    return np.nanmean(iou), np.nanmean(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sa, Ia, Pa, Ga = per_image_arrays(a.a)
    sb, Ib, Pb, Gb = per_image_arrays(a.b)
    if not (sa == sb).all():
        raise SystemExit("image sets differ")
    assert np.allclose(Ga, Gb)
    ma, mb = metrics(Ia, Pa, Ga), metrics(Ib, Pb, Gb)
    rng = np.random.default_rng(a.seed)
    n = len(sa)
    d = np.zeros((a.n, 2))
    for k in range(a.n):
        idx = rng.integers(0, n, n)
        xa, xb = metrics(Ia[idx], Pa[idx], Ga[idx]), metrics(Ib[idx], Pb[idx], Gb[idx])
        d[k] = np.subtract(xb, xa)
    res = dict(a=a.a, b=a.b, n_images=n, n_boot=a.n,
               mIoU_a=ma[0], mIoU_b=mb[0], mAcc_a=ma[1], mAcc_b=mb[1],
               d_mIoU=mb[0] - ma[0], d_mAcc=mb[1] - ma[1],
               d_mIoU_ci95=list(np.percentile(d[:, 0], [2.5, 97.5])), d_mAcc_ci95=list(np.percentile(d[:, 1], [2.5, 97.5])),
               p_one_sided_mIoU=float((d[:, 0] <= 0).mean()), p_one_sided_mAcc=float((d[:, 1] <= 0).mean()),
               p_both_improve=float(((d[:, 0] > 0) & (d[:, 1] > 0)).mean()))
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
