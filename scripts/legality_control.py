#!/usr/bin/env python
"""Part B step 5 (docs/SUBMISSION_READINESS.md): the legality-mask eval-only control, required if A6 wins.

A6 changes two things vs A1 at once: (i) the image-level target is decomposed into name x host, and (ii) an
impossible pair is made impossible by the legality mask. This script isolates (ii): decode the same checkpoint with
the legality mask on (legal_only=True, the real `hier` fusion) and off (legal_only=False, argmax over all 70x34
pairs, illegal ones included), with no retraining. Reports how often the unmasked argmax lands on an illegal pair, and
the resulting mIoU difference. VAL only, by construction (no --i_confirm_final_test path exists here).

python scripts/legality_control.py --ckpt checkpoints/<run>/best_single_mIoU.pth [--limit N]
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from src.datasets.plantseg import NUM_CLASSES, PlantSegEval, build_manifest
from src.datasets.taxonomy import decode_hier, taxonomy
from src.evaluation.inference import predict_lowres
from src.metrics.seg_metrics import ConfusionMatrix
from src.trainers.train import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(memory_format=torch.channels_last).cuda()
    model.load_state_dict(ck["model"])
    model.eval()

    man = build_manifest(cfg["data_root"], "val")
    if a.limit:
        man = man.head(a.limit)
    dl = DataLoader(PlantSegEval(man, tuple(cfg["data"]["scale"]), None, 0), 1, num_workers=6, pin_memory=True)

    t = taxonomy()
    cm_legal, cm_illegal = ConfusionMatrix(NUM_CLASSES, device="cuda"), ConfusionMatrix(NUM_CLASSES, device="cuda")
    n_images, n_flipped, n_illegal_wins = 0, 0, 0

    for x, y, stem in dl:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)[0]
        with torch.no_grad():
            probs, img = predict_lowres(model, x)
        if img is None or "name" not in img or "host" not in img:
            raise SystemExit(f"{a.ckpt} has no hierarchical (name/host) heads; this control only applies to A6-family runs")

        lesion = probs[0].argmax(0) != 0
        c_legal = int(decode_hier(img["name"], img["host"], legal_only=True)[0])
        c_illegal_allowed = int(decode_hier(img["name"], img["host"], legal_only=False)[0])
        n_images += 1
        if c_illegal_allowed != c_legal:
            n_flipped += 1
            n_h, n_i = t.flat_to_name[c_illegal_allowed], t.flat_to_host[c_illegal_allowed]
            if not t.legal[n_h, n_i]:
                n_illegal_wins += 1

        pred_legal = torch.zeros_like(lesion, dtype=torch.long)
        pred_legal[lesion] = c_legal
        pred_illegal = torch.zeros_like(lesion, dtype=torch.long)
        pred_illegal[lesion] = max(c_illegal_allowed, 0)  # illegal pair -> flat id -1 from decode_hier -> clamp to 0
        cm_legal.update(pred_legal, y)
        cm_illegal.update(pred_illegal, y)

    r_legal, r_illegal = cm_legal.compute(), cm_illegal.compute()
    res = dict(ckpt=a.ckpt, n_images=n_images, n_flipped_when_unmasked=n_flipped,
               n_illegal_pair_wins=n_illegal_wins, frac_illegal_pair_wins=n_illegal_wins / max(n_images, 1),
               mIoU_legal_mask=r_legal["mIoU"], mIoU_mask_off=r_illegal["mIoU"],
               mIoU_drop_without_mask=r_legal["mIoU"] - r_illegal["mIoU"],
               mAcc_legal_mask=r_legal["mAcc"], mAcc_mask_off=r_illegal["mAcc"])
    print(json.dumps(res, indent=2))
    import os
    os.makedirs("results/tables", exist_ok=True)
    json.dump(res, open("results/tables/legality_control.json", "w"), indent=2)


if __name__ == "__main__":
    main()
