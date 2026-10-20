#!/usr/bin/env python
"""Method overview figure (drawn from the implemented code: src/models/segmentor.py, src/losses, src/evaluation/inference.py)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

os.makedirs("results/figures/paper", exist_ok=True)
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
fig.patch.set_facecolor("#fcfcfb")
INK, MUTED = "#0b0b0b", "#52514e"


def box(x, y, w, h, text, fc, ec="#52514e", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else None, wrap=True)


def arrow(x0, y0, x1, y1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=MUTED, lw=1, linestyle=ls))


box(0.1, 1.9, 1.2, 0.9, "RGB image\n(short side 512)", "#eef3fb")
box(1.7, 0.7, 1.9, 3.75, "", "#eef3fb")
ax.text(2.65, 3.95, "ConvNeXt-L\n(ImageNet-22k)", ha="center", fontsize=8, weight="bold")
for i, (s, c) in enumerate([("stage 1  /4", 192), ("stage 2  /8", 384), ("stage 3  /16", 768), ("stage 4  /32", 1536)]):
    box(1.85, 2.9 - i * 0.62, 1.6, 0.48, f"{s}  ({c} ch)", "#ffffff", fs=7)
arrow(1.3, 2.35, 1.7, 2.35)
box(4.1, 1.6, 1.9, 1.8, "UPerNet decoder\nPPM (1,2,3,6) + FPN\nfuse at /4, 512 ch", "#e8f6ef")
for i in range(4):
    arrow(3.45, 3.14 - i * 0.62, 4.1, 2.5)
box(6.5, 2.1, 1.7, 0.8, "pixel logits\n116 classes\n(bg + 115 diseases)", "#e8f6ef")
arrow(6.0, 2.5, 6.5, 2.5)
box(4.1, 0.25, 1.9, 0.9, "image-level disease\nhead (A1): GAP(stage 4)\n→ LN → FC 115", "#fdf1e6", fs=7)
arrow(3.45, 1.28, 4.1, 0.7)
box(4.1, 3.6, 1.9, 0.75, "aux FCN head (stage 3)\ntraining only, w = 0.4", "#f4f4f2", fs=7)
arrow(3.45, 1.9, 4.1, 3.9, ls="--")
# losses
box(8.7, 3.25, 2.1, 1.15, "Training losses\nCE(pixels) [× size weights, A3]\n+ 0.4·CE(aux)\n+ 0.4·CE(image disease, A1)", "#f4f4f2", fs=7)
arrow(8.2, 2.7, 8.7, 3.5, ls="--"); arrow(6.0, 0.7, 8.7, 3.3, ls="--")
# inference
box(8.7, 1.45, 2.1, 1.25, "Inference\nmulti-scale (0.5–1.75) + flip TTA\n→ lesion mask = argmax ≠ bg", "#eef3fb", fs=7)
arrow(8.2, 2.4, 8.7, 2.1)
box(11.2, 1.45, 1.7, 1.25, "Single-disease\nfusion: all lesion\npixels ← one disease\n(Σ pixel probs\n[+ image head])", "#fdf1e6", fs=7)
arrow(10.8, 2.07, 11.2, 2.07); arrow(6.0, 0.55, 11.6, 1.45, ls=":")
box(11.2, 0.2, 1.7, 0.9, "116-class\nsegmentation map", "#e8f6ef", bold=True)
arrow(12.05, 1.45, 12.05, 1.1)
ax.text(0.1, 0.05, "Dashed: training-only paths. Dotted: optional use of the image-level head at inference. "
        "A3 size weights = per-pixel weights from lesion component area (training only).", fontsize=7, color=MUTED)
for e in ("png", "pdf"):
    fig.savefig(f"results/figures/paper/fig_architecture.{e}", dpi=300, bbox_inches="tight")
print("saved")
