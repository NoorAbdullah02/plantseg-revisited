"""Boundary F1 (BF score, Csurka et al. 2013) and Boundary IoU (Cheng et al. 2021), per class, accumulated over images."""
import cv2
import numpy as np


def _boundary(binary, width):
    b = binary.astype(np.uint8)
    er = cv2.erode(b, np.ones((3, 3), np.uint8), iterations=1)
    edge = b - er
    if width > 0:
        edge = cv2.dilate(edge, np.ones((2 * width + 1, 2 * width + 1), np.uint8))
    return edge > 0


def _inner_band(binary, d):
    b = binary.astype(np.uint8)
    er = cv2.erode(b, np.ones((2 * d + 1, 2 * d + 1), np.uint8), iterations=1)
    return (b - er) > 0


class BoundaryAccumulator:
    """Accumulates per-class boundary precision/recall counts (tolerance = ratio * image diagonal) and Boundary-IoU areas."""

    def __init__(self, num_classes, tol_ratio=0.0075, ignore_index=255):
        self.n, self.tol, self.ignore = num_classes, tol_ratio, ignore_index
        self.tp_p = np.zeros(num_classes); self.n_p = np.zeros(num_classes)
        self.tp_r = np.zeros(num_classes); self.n_g = np.zeros(num_classes)
        self.b_inter = np.zeros(num_classes); self.b_union = np.zeros(num_classes)

    def update(self, pred, gt):
        pred = np.asarray(pred); gt = np.asarray(gt)
        valid = gt != self.ignore
        d = max(1, int(round(self.tol * np.hypot(*gt.shape))))
        for c in np.union1d(np.unique(pred[valid]), np.unique(gt[valid])):
            c = int(c)
            pm, gm = (pred == c) & valid, (gt == c) & valid
            pb, gb = _boundary(pm, 0), _boundary(gm, 0)
            gb_d, pb_d = _boundary(gm, d), _boundary(pm, d)
            self.tp_p[c] += (pb & gb_d).sum(); self.n_p[c] += pb.sum()
            self.tp_r[c] += (gb & pb_d).sum(); self.n_g[c] += gb.sum()
            pi, gi = _inner_band(pm, d), _inner_band(gm, d)
            self.b_inter[c] += (pi & gi).sum(); self.b_union[c] += (pi | gi).sum()

    def compute(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(self.n_p > 0, self.tp_p / self.n_p, np.nan)
            r = np.where(self.n_g > 0, self.tp_r / self.n_g, np.nan)
            f = np.where(self.n_g > 0, np.where((p + r) > 0, 2 * p * r / (p + r), 0.0), np.nan)
            f = np.where((self.n_g > 0) & np.isnan(p), 0.0, f)  # GT boundary exists but nothing predicted
            biou = np.where(self.b_union > 0, self.b_inter / self.b_union, np.nan)
        return dict(mBF1=float(np.nanmean(f)), mBoundaryIoU=float(np.nanmean(biou)), BF1=f, BoundaryIoU=biou)
