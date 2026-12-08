"""Host/pathogen taxonomy for hierarchical decoding (P1).

PlantSeg class names are ``<host> <disease>``; the 115 disease classes are 70 distinct disease names on 34 hosts, and
every (name, host) pair that occurs in the taxonomy maps to exactly one flat class id (1..115).

This module is the single source of truth for that decomposition:
  * the two label spaces used by the heads (``name`` 70-way, ``host`` 34-way),
  * the flat<->(name, host) maps used by the loss (``flat_to_name``/``flat_to_host`` on the Taxonomy object),
  * the legality mask: which (name, host) combinations exist at all, so impossible pairs can be made impossible at
    inference instead of merely unlikely.

Built from results/audit/class_distribution.csv (the audit's class table, itself derived from the dataset metadata).
"""
import functools

import numpy as np
import pandas as pd
import torch

CARDS = "results/audit/class_distribution.csv"
N_FLAT = 116  # 0 = background, 1..115 = diseases (the model's 116 output channels)
BG_NAME = "__background__"


class Taxonomy:
    def __init__(self, csv=CARDS):
        cd = pd.read_csv(csv).sort_values("class_id").reset_index(drop=True)
        assert len(cd) == N_FLAT, f"expected {N_FLAT} classes in {csv}, got {len(cd)}"
        cd["disease"] = [BG_NAME if p == "-" else n.replace(p.lower() + " ", "", 1)
                         for n, p in zip(cd["name"], cd["plant"])]
        self.class_names = cd["name"].tolist()
        self.hosts = sorted(cd["plant"].iloc[1:].unique().tolist())
        self.names = sorted(cd["disease"].iloc[1:].unique().tolist())
        self.host_index = {h: i for i, h in enumerate(self.hosts)}
        self.name_index = {n: i for i, n in enumerate(self.names)}
        # flat class id -> (name id, host id); background has no pair (-1)
        self.flat_to_name = np.full(N_FLAT, -1, dtype=np.int64)
        self.flat_to_host = np.full(N_FLAT, -1, dtype=np.int64)
        # (name, host) -> flat class id, and the legality mask derived from it
        self.pair_to_flat = np.full((len(self.names), len(self.hosts)), -1, dtype=np.int64)
        for i in range(1, N_FLAT):
            r = cd.iloc[i]
            n, h = self.name_index[r["disease"]], self.host_index[r["plant"]]
            self.flat_to_name[i], self.flat_to_host[i] = n, h
            assert self.pair_to_flat[n, h] == -1, f"duplicate (name, host) pair at class {i}"
            self.pair_to_flat[n, h] = i
        self.legal = self.pair_to_flat >= 0
        # every disease class must be reachable as a legal pair, and no legal pair may point at background
        assert (self.flat_to_name[1:] >= 0).all() and (self.flat_to_host[1:] >= 0).all()
        assert self.legal.sum() == N_FLAT - 1, f"{self.legal.sum()} legal pairs for {N_FLAT - 1} disease classes"
        assert (self.pair_to_flat[self.legal] >= 1).all()

    @property
    def n_names(self):
        return len(self.names)

    @property
    def n_hosts(self):
        return len(self.hosts)

    def describe(self):
        return dict(classes=N_FLAT, diseases=N_FLAT - 1, names=self.n_names, hosts=self.n_hosts,
                    legal_pairs=int(self.legal.sum()))


@functools.lru_cache(maxsize=1)
def taxonomy(csv=CARDS):
    return Taxonomy(csv)


@functools.lru_cache(maxsize=1)
def hier_sizes():
    """(n_names, n_hosts) for the two heads."""
    t = taxonomy()
    return t.n_names, t.n_hosts


@functools.lru_cache(maxsize=8)
def pair_tensors(device="cpu"):
    """(legal mask [n_names, n_hosts] bool, pair->flat id [n_names*n_hosts] long) as tensors on `device`."""
    t = taxonomy()
    return (torch.as_tensor(t.legal, device=device),
            torch.as_tensor(t.pair_to_flat.reshape(-1), device=device))


def decode_hier(name_prob, host_prob, pix_prob=None, legal_only=True):
    """Decode image-level name/host probabilities (plus optional pixel evidence) to one flat class id.

    name_prob: (B, 71) and host_prob: (B, 34) probabilities; pix_prob: optional (B, 115) disease probabilities
    ("pix" = the segmentation evidence summarised over the predicted lesion area). With `legal_only` (default), only
    legal (name, host) pairs are scored, so the result can never be a pair PlantSeg does not contain. With
    `legal_only=False`, illegal pairs compete too (the Part B step 5 control: how often does the unmasked argmax land
    on an illegal pair?); illegal winners map to flat id -1 rather than a real class. Returns a (B,) long tensor of
    flat ids.
    """
    legal, pair_flat = pair_tensors(str(name_prob.device))
    score = name_prob.clamp_min(1e-8).log()[:, :, None] + host_prob.clamp_min(1e-8).log()[:, None, :]
    if pix_prob is not None:
        if pix_prob.shape[1] != N_FLAT - 1:
            raise ValueError(f"pixel evidence must be {N_FLAT - 1}-way (one column per disease), got {pix_prob.shape[1]}")
        # gather the 115-way pixel evidence onto the (name, host) grid; illegal slots use a placeholder index and are
        # masked out below, so their value does not matter
        score = score + pix_prob.clamp_min(1e-8).log().index_select(1, pair_flat.clamp_min(1) - 1).view(*score.shape)
    if legal_only:
        score = score.masked_fill(~legal.unsqueeze(0), float("-inf"))
    best = score.reshape(score.shape[0], -1).argmax(1)
    return pair_flat[best]
