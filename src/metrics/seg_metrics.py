"""Dataset-level confusion-matrix metrics replicating mmseg IoUMetric (the official PlantSeg evaluator).

Conventions (identical to mmseg 1.x `IoUMetric.total_area_to_metrics`):
  * one confusion matrix accumulated over ALL pixels of ALL images (not a mean of per-image scores);
  * pixels whose GT == ignore_index are dropped; background (class 0) is a normal class and IS averaged;
  * IoU_c = I_c / U_c, Acc_c = I_c / GT_c; a class with U_c == 0 (IoU) or GT_c == 0 (Acc) is NaN
    and excluded from the mean (nanmean). A class absent from GT but predicted gets IoU 0 (counted).
  * Dice_c = 2 I_c / (P_c + GT_c), aAcc = sum I / sum GT.
"""
import numpy as np
import torch


class ConfusionMatrix:
    def __init__(self, num_classes, ignore_index=255, device="cpu"):
        self.n, self.ignore = num_classes, ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, pred, gt):
        """pred, gt: integer tensors of identical shape. Rows = GT, cols = prediction."""
        if pred.shape != gt.shape:
            raise ValueError(f"shape mismatch {pred.shape} vs {gt.shape}")
        k = gt != self.ignore
        g, p = gt[k].long(), pred[k].long()
        if g.numel() and (g.max() >= self.n or g.min() < 0):
            raise ValueError("GT label out of range")
        if p.numel() and (p.max() >= self.n or p.min() < 0):
            raise ValueError("prediction out of range")
        self.mat += torch.bincount(g * self.n + p, minlength=self.n * self.n).reshape(self.n, self.n).to(self.mat.device)

    def merge(self, other):
        self.mat += other.mat.to(self.mat.device)

    def compute(self):
        m = self.mat.double().cpu().numpy()
        inter = np.diag(m)
        gt = m.sum(1)
        pr = m.sum(0)
        union = gt + pr - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / union, np.nan)
            acc = np.where(gt > 0, inter / gt, np.nan)
            dice = np.where(gt + pr > 0, 2 * inter / (gt + pr), np.nan)
            prec = np.where(pr > 0, inter / pr, np.nan)
        return dict(mIoU=float(np.nanmean(iou)), mAcc=float(np.nanmean(acc)), mDice=float(np.nanmean(dice)),
                    aAcc=float(inter.sum() / max(gt.sum(), 1)), IoU=iou, Acc=acc, Dice=dice, Precision=prec,
                    gt_pixels=gt, pred_pixels=pr)


def binary_lesion_iou(mat):
    """Collapse the multiclass confusion matrix to lesion(any disease)-vs-background: separates *where* from *what*."""
    m = np.asarray(mat, dtype=np.float64)
    bb = m[0, 0]
    bl = m[0, 1:].sum()
    lb = m[1:, 0].sum()
    ll = m[1:, 1:].sum()
    correct_cls = np.trace(m[1:, 1:])
    return dict(lesion_IoU=ll / (ll + bl + lb), bg_IoU=bb / (bb + bl + lb),
                lesion_recall=ll / (ll + lb),
                disease_id_acc_on_detected_lesion=correct_cls / max(ll, 1))
