"""B4 Level 0: 2-layer MLP adapter on frozen NTv3-pre embeddings trained to predict functional (or control) targets.

The post-GELU hidden layer (512-d) is the new CpG representation. Identical architecture, steps, optimiser and seed for every arm.
"""
from __future__ import annotations

import numpy as np


def circular_shift_rows(Y: np.ndarray, chrom: np.ndarray, pos: np.ndarray, seed: int) -> np.ndarray:
    """Per-track circular shift along the position-sorted CpG order within each chromosome (rows -> same shape)."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(Y)
    for c in np.unique(chrom):
        rows = np.flatnonzero(chrom == c)
        rows = rows[np.argsort(pos[rows], kind="stable")]
        n = len(rows)
        sh = rng.integers(max(1, n // 20), n, size=Y.shape[1])
        idx = (np.arange(n)[:, None] - sh[None, :]) % n
        out[rows] = np.take_along_axis(Y[rows], idx, axis=0)
    return out


def permute_rows(Y: np.ndarray, train_rows: np.ndarray, seed: int) -> np.ndarray:
    """Jointly permute target rows among training rows (all tracks of a CpG move together)."""
    out = Y.copy()
    rng = np.random.default_rng(seed)
    out[train_rows] = Y[rng.permutation(train_rows)]
    return out


def fast_auroc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-column AUROC (Mann-Whitney via ranks); NaN when a column has a single class. scores/labels [n,K]."""
    from scipy.stats import rankdata
    r = np.apply_along_axis(rankdata, 0, scores)
    pos = labels.sum(0).astype(np.float64)
    neg = labels.shape[0] - pos
    auc = (np.where(labels > 0, r, 0).sum(0) - pos * (pos + 1) / 2) / (pos * neg)
    auc[(pos == 0) | (neg == 0)] = np.nan
    return auc


def build_adapter(d_in: int, k_out: int, hidden: int = 512):
    from torch import nn

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(d_in, hidden)
            self.l2 = nn.Linear(hidden, k_out)
            self.act = nn.GELU()

        def hidden_rep(self, x):
            return self.act(self.l1(x))

        def forward(self, x):
            return self.l2(self.hidden_rep(x))

    return Adapter()
