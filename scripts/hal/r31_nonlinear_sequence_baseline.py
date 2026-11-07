#!/usr/bin/env python3
"""R31 nonlinear sequence-only baseline: can gradient-boosted trees on k-mers recover what the S2F embeddings keep beyond linear composition?

Features per CpG (state_info_common.composition): k-mer frequencies k=1..6 in the 2-kb window + GC and CpG o/e at 200 bp / 1 kb / 5 kb.
Trees (sklearn HistGradientBoostingRegressor, fixed hyperparameters) predict train-patient mean beta, between-sample SD, replication timing,
chromosome-held-out with the frozen 5 folds (training rows subsampled to --n-train per fit).
Stacking, no leakage: for outer fold f the ridge is trained on tree predictions that are out-of-fold w.r.t. the training chromosomes
(nested: for each training fold g a tree fitted on the folds not in {f, g} predicts g); fold-f rows get the outer tree (fitted on all
folds != f). Ridge on [embedding PCs + tree prediction] vs ridge on [tree prediction] alone (recalibration baseline) -> incremental R2.
Outputs outputs/paper_state_info_v1/r31/{results,incremental}.csv + summary.md; the R25 linear-composition and embedding numbers are read
from r25/arm_*.csv.
  python scripts/hal/r31_nonlinear_sequence_baseline.py [--smoke] [--arms a b] [--selfcheck-only]
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import state_info_common as S

TARGETS = ("mean_beta", "sd_beta", "rt")
CHUNK = 50_000


def fit_predict(C, y, fold, excl, te, a):
    """Tree fitted on <= n_train rows (seed 17) of folds not in `excl`, predicting rows `te` (chunked: float64 copies are large)."""
    tr = np.flatnonzero(~np.isin(fold, excl))
    rows = np.sort(np.random.default_rng(17).choice(tr, min(a.n_train, len(tr)), replace=False))
    assert not np.isin(fold[rows], excl).any() and not np.isin(te, rows).any(), "leakage: a test row is in the tree training set"
    m = HistGradientBoostingRegressor(max_iter=a.max_iter, learning_rate=0.1, max_leaf_nodes=31, max_features=a.max_features,
                                      early_stopping=True, n_iter_no_change=15, validation_fraction=0.1, random_state=17)
    # shortcut: no hyperparameter search; early stopping uses a random 10% of the training rows (same chromosomes), never test rows
    m.fit(C[rows], y[rows])
    return np.concatenate([m.predict(C[te[i:i + CHUNK]]) for i in range(0, len(te), CHUNK)])


def tree_columns(C, Y, fold, a, d):
    """col[t][f]: tree prediction for every row, to be used as a stacking feature when the test fold is f.
    Rows of fold f: outer tree (trained on folds != f). Rows of training fold g: inner tree (trained on folds not in {f, g}). Cached per fit."""
    (d / "trees").mkdir(exist_ok=True)
    col, k, N = {}, 0, 3 * 5 * 5  # 5 outer + 20 inner fits per target
    for t in range(3):
        for f in range(5):
            col[t, f] = np.empty(len(fold))
            for g in range(5):
                p = d / "trees" / f"t{t}_f{f}_g{g}.npy"  # g == f: outer fit; g != f: inner fit predicting fold g
                if not p.exists():
                    t0 = time.time()
                    np.save(p, fit_predict(C, Y[:, t], fold, [f] if g == f else [f, g], np.flatnonzero(fold == g), a))
                    print(f"tree {TARGETS[t]} f{f} g{g} {time.time() - t0:.0f}s", flush=True)
                col[t, f][fold == g] = np.load(p)
                k += 1
                print(f"step {k}/{N}", flush=True)
    return col


def outer_oof(col, t, fold):
    return np.concatenate([col[t, f][fold == f] for f in range(5)])[np.argsort(np.concatenate([np.flatnonzero(fold == f) for f in range(5)]))]


def stack_oof(Z, col, Y, fold, t, label=""):
    """Pooled OOF (original row order) of ridge on [Z[f], tree column of fold f]; Z = None: tree column only. Z[f]: PCs fitted without fold f."""
    oof = np.full(len(fold), np.nan)
    for f in range(5):
        X = col[t, f][:, None] if Z is None else np.c_[Z[f], col[t, f]]
        te, o, _ = S.ridge_fold(X, Y[:, t], fold, f)
        oof[te] = o[:, 0]
        print(label, TARGETS[t], f"step {f + 1}/5", flush=True)
    return oof


def r25_value(od25, arm, variant, target):
    p = od25 / f"arm_{arm}.csv"
    if not p.exists():
        return (np.nan,) * 3
    r = pd.read_csv(p); r = r[(r.metric == "r2") & (r.variant == variant) & (r.target == target)]
    return tuple(r[["value", "ci_lo", "ci_hi"]].iloc[0]) if len(r) else (np.nan,) * 3


def selfcheck():
    """Trees must capture an interaction that ridge cannot; nested columns must be out-of-fold and stackable without leaking."""
    S.selfcheck()
    rng = np.random.default_rng(0); n = 4000
    C = rng.normal(size=(n, 8)).astype(np.float32); fold = rng.integers(0, 5, n)
    y = np.sign(C[:, 0] * C[:, 1]) + 0.1 * rng.normal(size=n); Y = np.c_[y, y, y]
    a = argparse.Namespace(n_train=3000, max_iter=100, max_features=1.0)
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        col = tree_columns(C, Y, fold, a, pathlib.Path(tmp))
    oof, rows = outer_oof(col, 0, fold), np.arange(n)
    r2 = lambda p, yy: 1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()  # noqa: E731
    lin = np.full(n, np.nan)
    for f in range(5):
        te, o, _ = S.ridge_fold(C, y, fold, f); lin[te] = o[:, 0]
    assert r2(oof, y[rows]) > 0.5 > 0.1 > r2(lin, y), "trees must beat ridge on a pure interaction"
    inner = np.concatenate([col[0, 0][fold == g] for g in range(1, 5)]); yi = np.concatenate([y[fold == g] for g in range(1, 5)])
    assert r2(inner, yi) > 0.3, "inner (nested) tree predictions must be informative"
    noise = rng.normal(size=(n, 4))  # an uninformative 'embedding' must add ~0 over the tree column
    base, plus = stack_oof(None, col, Y, fold, 0), stack_oof({f: noise for f in range(5)}, col, Y, fold, 0)
    assert abs(r2(plus, y) - r2(base, y)) < 0.03, "noise embedding adds R2: leakage in the stacking"
    print("selfcheck r31 ok", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*"); ap.add_argument("--selfcheck-only", action="store_true")
    ap.add_argument("--kmax", type=int, default=6); ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--max-iter", type=int, default=300); ap.add_argument("--max-features", type=float, default=0.2)
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.kmax, a.n_train, a.max_iter = 32, 3000, 3, 3000, 30
        a.arms = a.arms or ["cpgpt_large_locus", "deepcpg_dna_locus", "regulatory_histone_dnase_v1"]
    selfcheck()
    if a.selfcheck_only:
        return
    od, od25 = S.outdir("r31", a.smoke), S.outdir("r25", a.smoke); U = S.universe(a.smoke)
    C = S.composition(U, a.kmax, od); S.comp_selfcheck(C, a.kmax)
    valid = U.valid.to_numpy(); ids, fold = U.cpg_idx.to_numpy()[valid], U.fold.to_numpy()[valid]
    chrom = U.chrom.to_numpy()[valid]; Y = U[["mean", "sd", "rt"]].to_numpy(np.float64)[valid]
    C = C[valid]  # float32 (n x 5466 at k<=6): ~9 GB
    print(f"universe {len(U)} CpGs, valid {len(ids)}, features {C.shape[1]}, trees on <= {a.n_train} rows per fit", flush=True)
    col = tree_columns(C, Y, fold, a, od); del C
    bb = S.boot(); rows, inc = [], []
    tree = {t: S.r2_ci(bb, Y[:, t], outer_oof(col, t, fold), chrom) for t in range(3)}
    recal = {t: S.r2_ci(bb, Y[:, t], stack_oof(None, col, Y, fold, t), chrom) for t in range(3)}
    for t, name in enumerate(TARGETS):
        for v, r in (("trees", tree[t]), ("trees_recal", recal[t])):
            rows.append(dict(arm="trees", target=name, variant=v, value=r[0], ci_lo=r[1], ci_hi=r[2], n=len(ids)))
        rows.append(dict(arm="composition", target=name, variant="composition_linear", n=len(ids),
                         **dict(zip(("value", "ci_lo", "ci_hi"), r25_value(od25, "composition", "composition", name)))))
    for arm in a.arms or list(S.ARMS) + list(S.ENCODE):
        fcsv = od / f"arm_{arm}.csv"
        if fcsv.exists():
            continue
        t0 = time.time(); store = S.load_store(arm); X = store.load(U.cpg_idx.to_numpy())
        Zs = {}
        for f in range(5):  # PCs are fold-specific (fitted on training chromosomes); cached by R25
            Zs[f] = S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, od25))[valid]
        del X; arow = []
        for t, name in enumerate(TARGETS):
            r = S.r2_ci(bb, Y[:, t], stack_oof(Zs, col, Y, fold, t, arm), chrom)
            d = r[3] - recal[t][3]
            arow.append(dict(arm=arm, target=name, variant="emb+trees", value=r[0], ci_lo=r[1], ci_hi=r[2], n=len(ids)))
            arow.append(dict(arm=arm, target=name, variant="embedding", n=len(ids), **dict(zip(("value", "ci_lo", "ci_hi"), r25_value(od25, arm, "embedding", name)))))
            arow.append(dict(arm=arm, target=name, variant="incremental_over_trees", value=r[0] - recal[t][0],
                             ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), n=len(ids)))
        pd.DataFrame(arow).assign(seconds=time.time() - t0).to_csv(fcsv, index=False)
        print(arm, "done in", round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(od / "base_trees_composition.csv", index=False)
    R = pd.concat([pd.DataFrame(rows)] + [pd.read_csv(f) for f in sorted(od.glob("arm_*.csv"))]); R["family"] = R.arm.map(S.FAMILY)
    R.to_csv(od / "results.csv", index=False); R[R.variant == "incremental_over_trees"].to_csv(od / "incremental.csv", index=False)
    base = R[R.arm.isin(["composition", "trees"])].pivot_table(index="target", columns="variant", values="value")
    piv = R[~R.arm.isin(["composition", "trees"])].pivot_table(index=["target", "arm"], columns="variant", values="value").join(base, on="target")
    cols = [c for c in ("composition_linear", "trees", "trees_recal", "embedding", "emb+trees", "incremental_over_trees") if c in piv]
    (od / "summary.md").write_text(
        "# R31 nonlinear sequence baseline\n\nPooled chromosome-held-out R2. composition_linear = R25 ridge on k<=4 composition (arm composition); trees = boosted "
        f"trees on k<=6 + GC/CpG o/e (<= {a.n_train} training rows per fit); trees_recal = ridge on the tree prediction only; embedding = R25 ridge on the "
        "embedding PCs; emb+trees = ridge on [PCs + nested out-of-fold tree prediction]; incremental = emb+trees - trees_recal (CI: chromosome bootstrap of the "
        "difference). CIs in results.csv.\n\n```\n" + piv[cols].round(3).to_string() + "\n```\n")
    print((od / "summary.md").read_text())


if __name__ == "__main__":
    main()
