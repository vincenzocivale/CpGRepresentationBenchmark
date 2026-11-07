"""Mean-beta decodability (PHASE 3): linear decodability of the per-CpG TRAIN-patient mean beta from a locus embedding.

Target: mean over patients.npz['train'] ONLY (never validation/test) for all universe loci, via encode_atlas.biology.methylation_moments.
Probe: the frozen chromosome-blocked ridge (bioval_v2_launch.chrom_probes.ridge_blocked_cv; chr1..22, 5 folds, seed 17;
scaler on train chromosomes only; identical alpha grid / inner-CV rule for every arm). Statistics: pooled OOF R2/Pearson/
Spearman/MSE, chromosome-block bootstrap (B=1000, seed 17, shared draws), paired R2 contrasts. Embeddings are aligned by cpg_idx.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from cpg_repr_benchmark.bioval_v2_launch import chrom_probes as cp
from cpg_repr_benchmark.bioval_v2_launch.block_bootstrap import (
    BlockBootstrap, RankPlan, block_index, contrast, percentile_ci, weighted_mean, weighted_pearson, weighted_r2,
    weighted_spearman)
from cpg_repr_benchmark.biological_validation_v2.splits import chromosome_blocked_folds
from cpg_repr_benchmark.bioval_v2_launch.embedding_eval import assert_readable

CHROMS = tuple(f"chr{i}" for i in range(1, 23))


def min_count(n_train: int) -> int:
    return max(20, int(n_train * 0.5))  # same low-observation rule as encode_atlas.campaign


def build_target(beta_h5, patients_npz, out_npz, batch_size=64):
    """Stream train-patient moments for all columns of the beta file; save mean/variance/count aligned to its cpg_idx."""
    import h5py
    from cpg_repr_benchmark.encode_atlas.biology import methylation_moments
    out_npz = Path(out_npz)
    assert_readable(out_npz)
    with np.load(patients_npz, allow_pickle=False) as h:  # only the train index vector is read
        train, names = np.asarray(h["train"]), np.asarray(h["sample_names"]).astype(str)
    with h5py.File(beta_h5, "r") as f:
        if not np.array_equal(f["sample_name"][:].astype(str), names):
            raise ValueError("patient axis of beta file differs from patients.npz")
        cpg = f["cpg_idx"][:].astype(np.int64)
        mean, var, count = methylation_moments(f["beta"], train, np.arange(len(cpg)), batch_size=batch_size)
    mean = mean.copy()
    mean[count < min_count(len(train))] = np.nan
    np.savez_compressed(out_npz, cpg_idx=cpg, mean=mean, variance=var, count=count, train_rows=np.sort(train))
    prov = {"patients_npz": str(patients_npz), "patients_npz_sha256": hashlib.sha256(Path(patients_npz).read_bytes()).hexdigest(),
            "split_used": "train", "n_train_patients": int(len(train)), "train_rows_sha256": hashlib.sha256(np.sort(train).astype(np.int64).tobytes()).hexdigest(),
            "beta_h5": str(beta_h5), "n_loci": int(len(cpg)), "min_count_rule": min_count(len(train)),
            "n_loci_below_min_count": int(np.isnan(mean).sum()), "note": "validation/test patients never read"}
    out_npz.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    return prov


def align_target(target_npz, cpg_ids):
    """mean beta aligned BY cpg_idx to cpg_ids (raises if any locus is absent)."""
    with np.load(target_npz) as h:
        ids, m = h["cpg_idx"], h["mean"]
    o = np.argsort(ids)
    pos = np.searchsorted(ids[o], cpg_ids)
    if (pos >= len(ids)).any() or (ids[o][np.minimum(pos, len(ids) - 1)] != cpg_ids).any():
        raise ValueError("target does not cover the locus universe")
    return m[o[pos]]


def folds_for(chroms):
    cmap = chromosome_blocked_folds(list(CHROMS), 5, seed=17)
    return np.array([cmap[c] for c in chroms])


def probe_arm(X, y, fold):
    r = cp.ridge_blocked_cv(X, y, fold)
    return r["oof"][:, 0], r["alpha"][:, 0]


class Scorer:
    def __init__(self, y, pred):
        self.y, self.p = np.asarray(y, np.float64), np.asarray(pred, np.float64)
        self.py, self.pp = RankPlan(self.y), RankPlan(self.p)

    stats = ("r2", "pearson", "spearman", "mse")

    def fn(self, name):
        return {"r2": lambda w: weighted_r2(self.y, self.p, w), "pearson": lambda w: weighted_pearson(self.y, self.p, w),
                "spearman": lambda w: weighted_spearman(self.py, self.pp, w),
                "mse": lambda w: weighted_mean((self.y - self.p) ** 2, w)}[name]


def summarize(y, pred, chroms, bb=None):
    bb = bb or BlockBootstrap(np.array(sorted(CHROMS)), 1000, 17)
    blk = block_index(chroms, bb.names)
    sc, one = Scorer(y, pred), np.ones(len(y))
    out, reps = {}, {}
    for s in Scorer.stats:
        f = sc.fn(s)
        reps[s] = bb.replicates(f, blk)
        lo, hi = percentile_ci(reps[s])
        out[s], out[s + "_ci_lo"], out[s + "_ci_hi"] = f(one), lo, hi
    return out, reps
