#!/usr/bin/env python
"""Measure params, peak VRAM and train-step time for candidate backbones (synthetic batch; BF16).

Note: timings are affected by any other process sharing the GPU; that is recorded in the output.
"""
import argparse
import json
import subprocess
import time

import torch

from src.losses.losses import SegLoss
from src.models.segmentor import Segmentor

CANDIDATES = {
    "convnext_base.fb_in22k": None,
    "convnext_large.fb_in22k": None,
    "convnext_base.dinov3_lvd1689m": None,
    "convnext_large.dinov3_lvd1689m": None,
    "convnextv2_base.fcmae_ft_in22k_in1k": None,
    "convnextv2_large.fcmae_ft_in22k_in1k": None,
    "vit_base_patch16_dinov3.lvd1689m": (2, 5, 8, 11),
    "vit_large_patch16_dinov3.lvd1689m": (5, 11, 17, 23),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--models", nargs="*", default=list(CANDIDATES))
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--out", default="results/baselines/profile.jsonl")
    a = ap.parse_args()
    others = subprocess.check_output("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader", shell=True, text=True)
    crit = SegLoss(116).cuda()
    for name in a.models:
        rec = dict(model=name, batch=a.batch, crop=a.crop, grad_ckpt=a.grad_ckpt, other_gpu_procs=others.strip().splitlines())
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m = Segmentor(name, pretrained=True, grad_ckpt=a.grad_ckpt, vit_indices=CANDIDATES[name]).cuda()
            m = m.to(memory_format=torch.channels_last)
            rec["params_M"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
            rec["backbone_params_M"] = round(sum(p.numel() for p in m.backbone.parameters()) / 1e6, 2)
            opt = torch.optim.AdamW(m.parameters(), 1e-5)
            x = torch.randn(a.batch, 3, a.crop, a.crop, device="cuda").contiguous(memory_format=torch.channels_last)
            y = torch.randint(0, 116, (a.batch, a.crop, a.crop), device="cuda")
            times = []
            for i in range(8):
                torch.cuda.synchronize(); t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m(x)
                loss, _ = crit(o, y)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); times.append(time.time() - t0)
            rec["sec_per_iter"] = round(sum(times[3:]) / len(times[3:]), 3)
            rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            rec["status"] = "ok"
            del m, opt, o, loss
        except torch.OutOfMemoryError as e:
            rec["status"] = "OOM"; rec["error"] = str(e)[:200]
        except Exception as e:  # recorded explicitly (e.g. weights unavailable); not silenced
            rec["status"] = f"error:{type(e).__name__}"; rec["error"] = str(e)[:300]
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
