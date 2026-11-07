"""Synthetic invariants for genomic_context_decodability (no real embeddings or annotations)."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from cpg_repr_benchmark import genomic_context_decodability as gcd


def toy(n=3000, d=8, seed=0):
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 5, n)
    y = rng.integers(0, 4, n)
    X = rng.normal(size=(n, d)) + np.eye(4)[y] @ rng.normal(size=(4, d)) * 2
    tss = X[:, 0] * .5 + rng.normal(size=n) * .3
    return X.astype(np.float32), y, tss, fold


def test_weighted_scorers_match_sklearn_at_unit_weights():
    X, y, _, fold = toy()
    proba = gcd.multiclass_oof(X, y, fold, 4)["proba"]
    assert np.isfinite(proba).all() and np.allclose(proba.sum(1), 1, atol=1e-5)
    s, w = gcd.MulticlassScorer(y, proba), np.ones(len(y))
    assert abs(s.macro_auroc(w) - roc_auc_score(y, proba, multi_class="ovr", average="macro")) < 1e-9
    assert abs(s.macro_f1(w) - f1_score(y, proba.argmax(1), average="macro")) < 1e-9
    assert s.macro_auroc(w) > 0.7  # signal is decodable


def test_integer_weights_equal_row_duplication():
    X, y, _, fold = toy(800)
    proba = gcd.multiclass_oof(X, y, fold, 4)["proba"]
    w = np.random.default_rng(1).integers(0, 3, len(y)).astype(float)
    idx = np.repeat(np.arange(len(y)), w.astype(int))
    a, b = gcd.MulticlassScorer(y, proba), gcd.MulticlassScorer(y[idx], proba[idx])
    assert abs(a.macro_auroc(w) - b.macro_auroc(np.ones(len(idx)))) < 1e-9
    assert abs(a.macro_f1(w) - b.macro_f1(np.ones(len(idx)))) < 1e-9


def test_ridge_probe_decodes_and_alpha_is_from_grid():
    X, _, tss, fold = toy()
    labels = pd.DataFrame({"context": np.zeros(len(X), np.int8), "tss": tss})
    from cpg_repr_benchmark.bioval_v2_launch import chrom_probes as cp
    out = cp.ridge_blocked_cv(X, labels.tss.to_numpy(), fold, alphas=gcd.RIDGE_ALPHAS)
    assert set(np.unique(out["alpha"])) <= set(gcd.RIDGE_ALPHAS)
    sc = gcd.RegressionScorer(tss, out["oof"][:, 0])
    assert sc.spearman(np.ones(len(tss))) > 0.8 and sc.r2(np.ones(len(tss))) > 0.6 and sc.mae(np.ones(len(tss))) < 0.5


def test_zero_vector_rows_do_not_break_probes():
    X, y, _, fold = toy()
    X[::50] = 0
    assert np.isfinite(gcd.multiclass_oof(X, y, fold, 4)["proba"]).all()
