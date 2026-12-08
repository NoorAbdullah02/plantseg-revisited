#!/usr/bin/env python
"""Evaluate a checkpoint on val or (locked) test with the full metric suite.

python -m src.evaluation.evaluate --ckpt checkpoints/<run>/best_single_mIoU.pth --split val --fusion single
Test evaluation requires --i_confirm_final_test so it is never run by accident during development; every test
evaluation is appended to results/test_eval_log.jsonl (an audit trail of how often the test set was touched).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.plantseg import NUM_CLASSES, PlantSegEval, build_manifest
from src.evaluation.inference import image_disease_pred, predict_labels, predict_lowres
from src.metrics.boundary import BoundaryAccumulator
from src.metrics.seg_metrics import ConfusionMatrix, binary_lesion_iou
from src.trainers.train import build_model

SIZE_BINS = [(0, 0.001, "tiny"), (0.001, 0.01, "small"), (0.01, 0.05, "medium"), (0.05, 1.01, "large")]
MIN_COMPONENT_PX = 17  # components <=16 px are annotation specks (audit) -> excluded from lesion-size analysis


def component_stats(pred, gt):
    """Per GT lesion component: relative area and fraction of its pixels predicted with the correct class."""
    rows = []
    area = gt.size
    for c in np.unique(gt):
        if c == 0 or c == 255:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((gt == c).astype(np.uint8), connectivity=8)
        hit = (pred == c)
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if a < MIN_COMPONENT_PX:
                continue
            comp = lab == k
            rows.append((int(c), a / area, float(hit[comp].mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, nargs="+", help="one checkpoint, or several for a probability-averaging ensemble")
    ap.add_argument("--ext_cls", nargs="*", default=None,
                    help="CSV(s) of image-level disease probabilities (index=stem, 115 cols) from src.trainers.train_cls; "
                         "averaged and used as the image-level distribution for the cls / cls+pix fusions")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--fusion", default="none")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--scales", type=float, nargs="*", default=[1.0], help="TTA ratios, official: 0.5 0.75 1.0 1.25 1.5 1.75")
    ap.add_argument("--fusions", nargs="*", default=None, help="evaluate several fusion rules in one pass (summary only)")
    ap.add_argument("--short_side", type=int, default=None, help="override eval short side (default: training config, 512)")
    ap.add_argument("--mem_fraction", type=float, default=None, help="cap this process's GPU memory (when sharing the GPU)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--i_confirm_final_test", action="store_true")
    ap.add_argument("--no_boundary", action="store_true")
    ap.add_argument("--prior_t", type=float, default=0.0,
                    help="post-hoc prior correction p(c) <- p(c)*prior_c^t (train-pixel prior); t chosen on VAL only. "
                         "Re-calibrates logit-adjusted models (A2) between balanced (t=0) and frequency-aware (t=1)")
    ap.add_argument("--offload", action="store_true",
                    help="ensembles: keep models on CPU and move one at a time to the GPU (identical results, less memory)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test only: first N images")
    ap.add_argument("--corruption", default=None)
    ap.add_argument("--severity", type=int, default=0)
    a = ap.parse_args()
    if a.split == "test" and not a.i_confirm_final_test:
        raise SystemExit("test split is locked; pass --i_confirm_final_test for the final evaluation only")

    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    models = []
    for path in a.ckpt:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        cfg["model"]["pretrained"] = False
        m_ = build_model(cfg).to(memory_format=torch.channels_last)
        m_ = m_ if a.offload else m_.cuda()
        m_.load_state_dict(ck["model"])
        models.append(m_.eval())
    model = models[0]
    prior_pow = None
    if a.prior_t:
        from src.losses.losses import train_class_prior
        prior_pow = (train_class_prior().clamp_min(1e-12) ** a.prior_t).cuda()
    ext = None
    if a.ext_cls:
        ext = sum(pd.read_csv(f, index_col=0) for f in a.ext_cls) / len(a.ext_cls)
    man = build_manifest(cfg["data_root"], a.split)
    if a.limit:
        man = man.head(a.limit)
    dedup = set()
    if a.split == "test":
        dedup = set(pd.read_csv("results/audit/test_images_with_trainval_duplicates.csv").stem)
    dl = DataLoader(PlantSegEval(man, (4 * a.short_side, a.short_side) if a.short_side else tuple(cfg["data"]["scale"]), a.corruption, a.severity), 1, num_workers=6, pin_memory=True)

    run = os.path.basename(os.path.dirname(a.ckpt[0])) + (f"+ens{len(a.ckpt)}" if len(a.ckpt) > 1 else "")
    run += f"+extcls{len(a.ext_cls)}" if a.ext_cls else ""
    out = a.out or os.path.join("results", "eval", f"{run}__{os.path.basename(a.ckpt[0])[:-4]}__{a.split}__{a.fusion}{'_flip' if a.flip else ''}{'_ms' if len(a.scales) > 1 else ''}{f'_s{a.short_side}' if a.short_side else ''}{f'_pt{a.prior_t:g}' if a.prior_t else ''}{f'__{a.corruption}{a.severity}' if a.corruption else ''}")
    os.makedirs(out, exist_ok=True)
    cm = ConfusionMatrix(NUM_CLASSES, device="cuda")
    cm_dedup = ConfusionMatrix(NUM_CLASSES, device="cuda")
    bacc = BoundaryAccumulator(NUM_CLASSES)
    per_img, comps = [], []
    extra_cms = {}
    torch.cuda.reset_peak_memory_stats()
    lat = []
    for x, y, stem in dl:
        stem = stem[0]
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)[0]
        torch.cuda.synchronize(); t0 = time.time()
        probs, img_sum, img_n = 0, {}, {}
        for m_ in models:
            if a.offload:
                m_.cuda()
            p_, c_ = predict_lowres(m_, x, flip=a.flip, scales=tuple(a.scales))
            if a.offload:
                m_.cpu()
            probs = probs + p_ / len(models)
            for k, v in (c_ or {}).items():   # image-level heads: cls (flat), name, host
                img_sum[k] = img_sum.get(k, 0) + v
                img_n[k] = img_n.get(k, 0) + 1
        cls = {k: v / img_n[k] for k, v in img_sum.items()} or None
        if a.prior_t:
            probs = probs * prior_pow.view(1, -1, 1, 1)
            probs = probs / probs.sum(1, keepdim=True)
        if ext is not None:   # external flat classifier replaces the flat image head (hier heads unaffected)
            cls = dict(cls or {})
            cls["cls"] = torch.tensor(ext.loc[stem].values, dtype=torch.float32, device=x.device)[None]
        extra = [f for f in (a.fusions or []) if f != a.fusion]
        preds = predict_labels(probs, cls, y.shape, (a.fusion, *extra))
        pred = preds[a.fusion]
        for f in extra:
            if f in preds:
                extra_cms.setdefault(f, ConfusionMatrix(NUM_CLASSES, device="cuda")).update(preds[f], y)
        torch.cuda.synchronize(); lat.append(time.time() - t0)
        cm.update(pred, y)
        if stem not in dedup:
            cm_dedup.update(pred, y)
        p, g = pred.cpu().numpy(), y.cpu().numpy()
        if not a.no_boundary:
            bacc.update(p, g)
        gc = int(g[g > 0][0]) if (g > 0).any() else 0
        les = p[p > 0]
        pc = int(np.bincount(les).argmax()) if les.size else 0
        # sparse per-image confusion stats for paired bootstrap of dataset-level metrics
        cls_ids = np.union1d(np.unique(g), np.unique(p))
        stats = {int(c): [int(((p == c) & (g == c)).sum()), int((p == c).sum()), int((g == c).sum())] for c in cls_ids}
        per_img.append(dict(stem=stem, gt_class=gc, pred_major_class=pc,
                            img_cls_pred=image_disease_pred(cls),
                            fg_iou=float(((p > 0) & (g > 0)).sum() / max(((p > 0) | (g > 0)).sum(), 1)),
                            dedup_excluded=stem in dedup, stats=json.dumps(stats)))
        comps += [(stem, *c) for c in component_stats(p, g)]

    r = cm.compute()
    res = dict(ckpt=a.ckpt[0], split=a.split, fusion=a.fusion, flip=a.flip, scales=a.scales, short_side=a.short_side, prior_t=a.prior_t, corruption=a.corruption, severity=a.severity, n_images=len(man), train_iter=ck.get("iter"),
               mIoU=r["mIoU"], mAcc=r["mAcc"], mDice=r["mDice"], aAcc=r["aAcc"], **binary_lesion_iou(cm.mat.cpu().numpy()),
               latency_ms_mean=1000 * float(np.mean(lat[5:])), peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
               n_params_M=sum(q.numel() for m_ in models for q in m_.parameters()) / 1e6, ckpts=a.ckpt, ext_cls=a.ext_cls)
    if not a.no_boundary:
        b = bacc.compute(); res.update(mBF1=b["mBF1"], mBoundaryIoU=b["mBoundaryIoU"])
    if a.split == "test":
        rd = cm_dedup.compute(); res.update(dedup_n_images=len(man) - len(dedup), dedup_mIoU=rd["mIoU"], dedup_mAcc=rd["mAcc"])
    res["fusion_summary"] = {f: dict(mIoU=(rr := c.compute())["mIoU"], mAcc=rr["mAcc"]) for f, c in extra_cms.items()}
    pi = pd.DataFrame(per_img)
    res["image_disease_acc_majority"] = float((pi.gt_class == pi.pred_major_class).mean())
    if pi.img_cls_pred.notna().all():
        res["image_disease_acc_cls_head"] = float((pi.gt_class == pi.img_cls_pred).mean())
    # rare-class analysis: train-frequency tertiles (fixed from train image counts)
    cd = pd.read_csv("results/audit/class_distribution.csv").set_index("class_id")
    fg = cd.loc[1:, "train_images"]
    terc = pd.qcut(fg.rank(method="first"), 3, labels=["rare", "medium", "frequent"])
    for t in ["rare", "medium", "frequent"]:
        ids = terc[terc == t].index.values
        res[f"mIoU_{t}"] = float(np.nanmean(r["IoU"][ids])); res[f"mAcc_{t}"] = float(np.nanmean(r["Acc"][ids]))
    cdf = pd.DataFrame(comps, columns=["stem", "class_id", "rel_area", "recall"])
    for lo, hi, nm in SIZE_BINS:
        s = cdf[(cdf.rel_area >= lo) & (cdf.rel_area < hi)]
        res[f"lesion_recall_{nm}"] = float(s.recall.mean()) if len(s) else None
        res[f"lesion_detect50_{nm}"] = float((s.recall >= 0.5).mean()) if len(s) else None
        res[f"n_lesions_{nm}"] = int(len(s))
    names = cd.name.values
    pc = pd.DataFrame(dict(class_id=range(NUM_CLASSES), name=names, IoU=r["IoU"], Acc=r["Acc"], Dice=r["Dice"],
                           Precision=r["Precision"], gt_pixels=r["gt_pixels"], pred_pixels=r["pred_pixels"],
                           train_images=cd.train_images.values))
    if not a.no_boundary:
        pc["BF1"] = b["BF1"]; pc["BoundaryIoU"] = b["BoundaryIoU"]
    pc.to_csv(os.path.join(out, "per_class.csv"), index=False)
    pi.to_csv(os.path.join(out, "per_image.csv"), index=False)
    cdf.to_csv(os.path.join(out, "lesion_components.csv"), index=False)
    np.save(os.path.join(out, "confusion.npy"), cm.mat.cpu().numpy())
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    if a.split == "test":
        with open("results/test_eval_log.jsonl", "a") as f:
            f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **{k: res[k] for k in
                                    ("ckpts", "ext_cls", "fusion", "flip", "scales", "mIoU", "mAcc")})) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
