import torch

from src.datasets.plantseg import NUM_CLASSES
from src.datasets.taxonomy import decode_hier, hier_sizes, taxonomy
from src.evaluation.inference import image_disease_pred, predict_labels
from src.losses.losses import SegLoss
from src.models.segmentor import Segmentor


def test_taxonomy_partitions_the_115_disease_classes():
    t = taxonomy()
    d = t.describe()
    assert d["classes"] == NUM_CLASSES and d["diseases"] == NUM_CLASSES - 1
    assert d["legal_pairs"] == NUM_CLASSES - 1, "every disease class is exactly one legal (name, host) pair"
    assert hier_sizes() == (d["names"], d["hosts"])
    # background has no pair; every disease class has both labels
    assert t.flat_to_name[0] == -1 and t.flat_to_host[0] == -1
    assert (t.flat_to_name[1:] >= 0).all() and (t.flat_to_host[1:] >= 0).all()
    # the known host-duplicate pair collapses to one disease name on two hosts
    i = t.class_names.index("broccoli alternaria leaf spot")
    j = t.class_names.index("cauliflower alternaria leaf spot")
    assert t.flat_to_name[i] == t.flat_to_name[j] and t.flat_to_host[i] != t.flat_to_host[j]


def _onehot(n, k):
    p = torch.full((1, n), 1e-6)
    p[0, k] = 1.0
    return p


def test_decode_returns_the_jointly_best_legal_pair():
    t = taxonomy()
    n = 5
    h = int(t.flat_to_host[t.pair_to_flat[n][t.pair_to_flat[n] >= 0][0]])
    flat = t.pair_to_flat[n, h]
    assert flat > 0
    got = int(decode_hier(_onehot(t.n_names, n), _onehot(t.n_hosts, h))[0])
    assert got == flat


def test_decode_never_returns_an_impossible_pair():
    t = taxonomy()
    # for one disease name, point the host head at every host in turn: only that name's legal hosts may win
    name = 0
    legal = {int(v) for v in t.pair_to_flat[name] if v >= 0}
    for h in range(t.n_hosts):
        flat = int(decode_hier(_onehot(t.n_names, name), _onehot(t.n_hosts, h))[0])
        assert flat in legal, f"host {h} decoded to an illegal (name, host) pair"
        if t.pair_to_flat[name, h] >= 0:
            assert flat == t.pair_to_flat[name, h]


def test_decode_with_pixel_evidence_stays_legal_and_moves_towards_the_evidence():
    t = taxonomy()
    name, host = int(t.flat_to_name[1]), int(t.flat_to_host[1])
    pix = torch.full((1, NUM_CLASSES - 1), 1e-6)
    pix[0, 6] = 1.0                       # pixel evidence favours flat class 7
    got = int(decode_hier(_onehot(t.n_names, name), _onehot(t.n_hosts, host), pix)[0])
    assert got in {int(t.pair_to_flat[name, host]), 7}


def test_hier_model_heads_and_loss():
    m = Segmentor("convnext_atto", num_classes=NUM_CLASSES, pretrained=False, hier_head=True).train()
    out = m(torch.randn(2, 3, 64, 64))
    n_names, n_hosts = hier_sizes()
    assert out["name"].shape == (2, n_names) and out["host"].shape == (2, n_hosts)
    assert "cls" not in out, "A6 keeps the flat head off so the comparison is one change only"
    crit = SegLoss(NUM_CLASSES, name_w=0.25, host_w=0.15)
    y = torch.zeros(2, 64, 64, dtype=torch.long)
    y[:, 10:30, 10:30] = 3
    loss, parts = crit(out, y, torch.tensor([3, 7]))
    assert {"name", "host"} <= set(parts) and torch.isfinite(loss)
    loss.backward()


def test_hier_fusion_relabels_the_lesion_and_is_skipped_without_heads():
    probs = torch.zeros(1, NUM_CLASSES, 4, 4)
    probs[0, 0] = 0.1
    probs[0, 2] = 0.9                       # segmentation favours class 2 on the whole image
    t = taxonomy()
    ip = {"name": _onehot(t.n_names, t.flat_to_name[1]), "host": _onehot(t.n_hosts, t.flat_to_host[1])}
    out = predict_labels(probs, ip, (4, 4), ("none", "hier", "hier+pix", "cls"))
    assert set(out) == {"none", "hier", "hier+pix"}, "cls needs a flat head; hier modes must work"
    assert set(out["hier"].unique().tolist()) == {1}
    assert ((out["hier"] != 0) == (out["none"] != 0)).all(), "lesion area is the segmentation's decision"
    # a model without hierarchical heads never returns hier output (not partially counted)
    assert set(predict_labels(probs, None, (4, 4), ("none", "hier", "hier+pix"))) == {"none"}


def test_image_disease_pred_uses_the_flat_head_when_present():
    t = taxonomy()
    flat = torch.zeros(1, NUM_CLASSES - 1)
    flat[0, 4] = 1.0
    assert image_disease_pred({"cls": flat}) == 5
    hier = {"name": _onehot(t.n_names, t.flat_to_name[9]), "host": _onehot(t.n_hosts, t.flat_to_host[9])}
    assert image_disease_pred(hier) == 9
    assert image_disease_pred(None) is None
