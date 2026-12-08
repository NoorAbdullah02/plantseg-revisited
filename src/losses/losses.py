"""Segmentation losses. Class priors/weights are computed from TRAIN pixel counts only (results/audit/class_distribution.csv)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE = 255


def train_class_prior(csv="results/audit/class_distribution.csv"):
    d = pd.read_csv(csv).sort_values("class_id")
    p = d.train_pixels.values.astype(np.float64)
    return torch.tensor(p / p.sum(), dtype=torch.float32)


def soft_dice_loss(logits, target, ignore=IGNORE, eps=1.0):
    """Multi-class soft Dice averaged over classes present in the batch GT."""
    valid = (target != ignore)
    t = target.clone(); t[~valid] = 0
    p = logits.float().softmax(1) * valid.unsqueeze(1)
    oh = F.one_hot(t, logits.shape[1]).permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    present = oh.sum((0, 2, 3)) > 0
    dice = (2 * inter + eps) / (den + eps)
    return 1 - dice[present].mean()


class SegLoss(nn.Module):
    """CE (+ optional logit adjustment, class weights, dice) on main/aux heads + optional image-level CE.

    logit_adjust_tau: Menon et al. 2021 logit-adjusted loss; adds tau*log(prior) to logits during TRAINING only.
    class_weight   : 'none' | 'inv_sqrt' (w_c ∝ prior_c^-1/2, normalised to mean 1, clipped to [0.1, 10]).
    name_w/host_w  : image-level CE on the hierarchical disease-name / host heads (P1). The targets are derived from
                     the image's flat disease id through the taxonomy, so nothing extra is labelled by hand.
    kd_w           : ensemble-distillation term (Part B step 10): plain CE between the main-head logits and a
                     precomputed teacher pseudo-label (the 3-seed A1 ensemble's "single"-fusion argmax on TRAIN,
                     see scripts/generate_ensemble_pseudolabels.py). This is hard-label distillation, not soft-KL
                     on a full probability distribution -- a deliberate simplification so the teacher's output
                     never needs to be stored as a per-class probability map (prohibitively large on disk) or
                     recomputed online during training (three extra ConvNeXt-L forward passes would not fit in
                     GPU memory alongside a training student on this hardware).
    """

    def __init__(self, num_classes=116, aux_w=0.4, dice_w=0.0, cls_w=0.0, logit_adjust_tau=0.0,
                 class_weight="none", prior=None, name_w=0.0, host_w=0.0, kd_w=0.0):
        super().__init__()
        self.aux_w, self.dice_w, self.cls_w, self.tau = aux_w, dice_w, cls_w, logit_adjust_tau
        self.name_w, self.host_w, self.kd_w = name_w, host_w, kd_w
        if name_w or host_w:
            from src.datasets.taxonomy import taxonomy
            t = taxonomy()
            self.register_buffer("flat_to_name", torch.tensor(t.flat_to_name, dtype=torch.long), persistent=False)
            self.register_buffer("flat_to_host", torch.tensor(t.flat_to_host, dtype=torch.long), persistent=False)
        prior = prior if prior is not None else train_class_prior()
        self.register_buffer("log_prior", prior.clamp_min(1e-12).log())
        w = None
        if class_weight == "inv_sqrt":
            w = prior.clamp_min(1e-12) ** -0.5
            w = (w / w.mean()).clamp(0.1, 10.0)
        elif class_weight != "none":
            raise ValueError(class_weight)
        self.register_buffer("w", w if w is not None else torch.ones(num_classes))
        self.use_w = w is not None

    def _ce_full(self, logits_lr, y, pw=None):
        logits = F.interpolate(logits_lr.float(), y.shape[-2:], mode="bilinear", align_corners=False)
        if self.tau:
            logits = logits + self.tau * self.log_prior.view(1, -1, 1, 1)
        if pw is None:
            return F.cross_entropy(logits, y, weight=self.w if self.use_w else None, ignore_index=IGNORE)
        # per-pixel weighted CE (H3/H4); normalised by the summed weights so the loss scale stays comparable
        l = F.cross_entropy(logits, y, weight=self.w if self.use_w else None, ignore_index=IGNORE, reduction="none")
        return (l * pw).sum() / pw.sum().clamp_min(1e-6)

    def _ce(self, logits, y, pw=None):
        """Upsample (if needed) + CE inside a checkpoint: the full-resolution logits are recomputed in backward."""
        if logits.requires_grad:
            return checkpoint(self._ce_full, logits, y, pw, use_reentrant=False)
        return self._ce_full(logits, y, pw)

    def _dice_full(self, logits_lr, y):
        return soft_dice_loss(F.interpolate(logits_lr.float(), y.shape[-2:], mode="bilinear", align_corners=False), y)

    def forward(self, out, y, img_cls=None, pixel_w=None, teacher_y=None):
        pw = pixel_w if pixel_w is not None and pixel_w.numel() else None
        parts = {"ce": self._ce(out["seg"], y, pw)}
        if self.kd_w and teacher_y is not None and teacher_y.numel():
            parts["kd"] = self.kd_w * self._ce(out["seg"], teacher_y)
        if "aux" in out and self.aux_w:
            parts["aux"] = self.aux_w * self._ce(out["aux"], y)
        if self.dice_w:
            parts["dice"] = self.dice_w * (checkpoint(self._dice_full, out["seg"], y, use_reentrant=False)
                                           if out["seg"].requires_grad else self._dice_full(out["seg"], y))
        if "cls" in out and self.cls_w and img_cls is not None:
            parts["cls"] = self.cls_w * F.cross_entropy(out["cls"].float(), img_cls - 1, label_smoothing=0.1)
        if self.name_w and "name" in out and img_cls is not None:
            tgt = self.flat_to_name[img_cls.long()]
            parts["name"] = self.name_w * F.cross_entropy(out["name"].float(), tgt, label_smoothing=0.1)
        if self.host_w and "host" in out and img_cls is not None:
            tgt = self.flat_to_host[img_cls.long()]
            parts["host"] = self.host_w * F.cross_entropy(out["host"].float(), tgt, label_smoothing=0.1)
        return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}
