import numpy as np
import pytest
import torch

from src.metrics.boundary import BoundaryAccumulator
from src.metrics.seg_metrics import ConfusionMatrix, binary_lesion_iou


def test_hand_computed_three_classes():
    # GT / prediction on 2x4 pixels, classes {0,1,2}, one ignored pixel
    gt = torch.tensor([[0, 0, 1, 1], [2, 2, 255, 0]])
    pr = torch.tensor([[0, 1, 1, 1], [2, 0, 2, 0]])
    cm = ConfusionMatrix(3)
    cm.update(pr, gt)
    r = cm.compute()
    # class0: GT {(0,0),(0,1),(1,3)} pred0 {(0,0),(1,1),(1,3)} -> I=2, U=4
    # class1: GT {(0,2),(0,3)} pred1 {(0,1),(0,2),(0,3)} -> I=2, U=3
    # class2: GT {(1,0),(1,1)} pred2 {(1,0)} (ignored pixel dropped) -> I=1, U=2
    assert np.allclose(r["IoU"], [2 / 4, 2 / 3, 1 / 2])
    assert np.allclose(r["Acc"], [2 / 3, 2 / 2, 1 / 2])
    assert np.isclose(r["mIoU"], np.mean([0.5, 2 / 3, 0.5]))
    assert np.isclose(r["mAcc"], np.mean([2 / 3, 1.0, 0.5]))
    assert np.isclose(r["aAcc"], 5 / 7)
    assert np.allclose(r["Dice"], [4 / 6, 4 / 5, 2 / 3])


def test_absent_class_conventions():
    # class 2 absent from GT and never predicted -> NaN, excluded; class 3 absent from GT but predicted -> IoU 0 counted
    gt = torch.tensor([0, 0, 1, 1])
    pr = torch.tensor([0, 3, 1, 1])
    cm = ConfusionMatrix(4)
    cm.update(pr, gt)
    r = cm.compute()
    assert np.isnan(r["IoU"][2]) and r["IoU"][3] == 0
    assert np.isnan(r["Acc"][2]) and np.isnan(r["Acc"][3])  # no GT pixels -> excluded from mAcc
    assert np.isclose(r["mIoU"], np.mean([0.5, 1.0, 0.0]))
    assert np.isclose(r["mAcc"], np.mean([0.5, 1.0]))


def test_dataset_level_accumulation_not_image_mean():
    cm = ConfusionMatrix(2)
    cm.update(torch.tensor([1, 1, 1, 1]), torch.tensor([1, 1, 1, 1]))  # image A perfect
    cm.update(torch.tensor([0]), torch.tensor([1]))                    # image B: one missed pixel
    r = cm.compute()
    assert np.isclose(r["IoU"][1], 4 / 5)  # pooled, not mean(1, 0)


def test_matches_mmseg_formula_random():
    rng = np.random.default_rng(0)
    n = 6
    gt = rng.integers(0, n, 5000); pr = rng.integers(0, n, 5000)
    gt[:100] = 255
    cm = ConfusionMatrix(n)
    cm.update(torch.from_numpy(pr), torch.from_numpy(gt))
    r = cm.compute()
    # reference: mmseg intersect_and_union
    k = gt != 255
    g, p = gt[k], pr[k]
    inter = np.bincount(g[g == p], minlength=n); ap = np.bincount(p, minlength=n); al = np.bincount(g, minlength=n)
    assert np.allclose(r["IoU"], inter / (ap + al - inter))
    assert np.allclose(r["Acc"], inter / al)


def test_out_of_range_raises():
    cm = ConfusionMatrix(3)
    with pytest.raises(ValueError):
        cm.update(torch.tensor([0]), torch.tensor([5]))


def test_binary_decomposition():
    m = np.array([[8, 1, 1], [1, 3, 1], [0, 0, 5]])
    b = binary_lesion_iou(m)
    # lesion-lesion = 3+1+0+5 = 9, bg->lesion = 2, lesion->bg = 1
    assert np.isclose(b["lesion_IoU"], 9 / 12)
    assert np.isclose(b["disease_id_acc_on_detected_lesion"], 8 / 9)


def test_boundary_perfect_and_empty():
    gt = np.zeros((64, 64), np.int64); gt[16:48, 16:48] = 1
    acc = BoundaryAccumulator(2)
    acc.update(gt.copy(), gt)
    r = acc.compute()
    assert np.isclose(r["BF1"][1], 1.0) and np.isclose(r["BoundaryIoU"][1], 1.0)
    acc2 = BoundaryAccumulator(2)
    acc2.update(np.zeros_like(gt), gt)
    assert acc2.compute()["BF1"][1] == 0.0


def test_checkpointed_loss_matches_plain():
    import torch.nn.functional as F
    from src.losses.losses import SegLoss
    torch.manual_seed(0)
    prior = torch.full((5,), 0.2)
    lr = torch.randn(2, 5, 8, 8, requires_grad=True)
    y = torch.randint(0, 5, (2, 32, 32)); y[0, :4] = 255
    crit = SegLoss(5, aux_w=0, prior=prior, logit_adjust_tau=1.0, dice_w=0.5)
    l1, _ = crit({"seg": lr}, y); l1.backward(); g1 = lr.grad.clone(); lr.grad = None
    up = F.interpolate(lr, (32, 32), mode="bilinear", align_corners=False) + prior.log().view(1, -1, 1, 1)
    from src.losses.losses import soft_dice_loss
    l2 = F.cross_entropy(up, y, ignore_index=255) + 0.5 * soft_dice_loss(up - prior.log().view(1, -1, 1, 1), y)
    l2.backward()
    assert torch.allclose(l1, l2, atol=1e-6) and torch.allclose(g1, lr.grad, atol=1e-6)


def test_unit_pixel_weights_equal_plain_ce():
    from src.losses.losses import SegLoss
    torch.manual_seed(1)
    lr = torch.randn(2, 5, 8, 8)
    y = torch.randint(0, 5, (2, 32, 32)); y[1, :3] = 255
    crit = SegLoss(5, aux_w=0, prior=torch.full((5,), 0.2))
    w = (y != 255).float()
    a, _ = crit({"seg": lr}, y)
    b, _ = crit({"seg": lr}, y, pixel_w=w)
    assert torch.allclose(a, b, atol=1e-6)
