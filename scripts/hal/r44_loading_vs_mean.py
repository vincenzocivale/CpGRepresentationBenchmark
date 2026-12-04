#!/usr/bin/env python3
"""R44: how much of the R19 co-variation probe (CpG loadings on the top-10 training-patient sample PCs) is just mean / SD?

Targets (same CpGs, folds, PCA-512, ridge as R19): raw loading V[c, j] and standardised loading V[c, j] / SD_c (correlation scale; SD = training-patient SD).
Baseline = gradient-boosted trees on the measured training mean mu, mu(1-mu) and SD (out-of-fold by chromosome). Per arm: embedding alone (must reproduce R19),
resid = baseline + ridge on the baseline residual, joint = ridge on [embedding, spline(mu), spline(SD), mu(1-mu)]; increments over the baseline with paired
chromosome-block bootstrap CIs, per PC and mean over the 10 PCs. Ridge alpha is per output column, so raw and standardised targets share one call without changing R19.
Outputs outputs/paper_state_info_v1/r44/{arm_<arm>.csv, results.csv}; no test split is read.
  python scripts/hal/r44_loading_vs_mean.py [--smoke] [--arms a b]
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

import r41_r40_sd_vs_mean as R41
import state_info_cohort as K
import state_info_common as S

K10 = 10
VARIANTS = ("baseline", "embedding", "resid", "joint")
# shortcut: the baseline residual used for the resid probe is the baseline fit on the same training chromosomes (in-sample, 3 smooth features), as R41
# shortcut: trees arm (R19 trees_kmer, 0.076 = composition level) not rerun; R31 trees on composition would need 100 more boosted fits


def r19_reference(arm, smoke):
    """R19 per-PC R2 of the embedding probe for this arm (Caduceus: R34 run), or None."""
    for d in (S.ROOT / ("outputs/paper_state_info_v1/r19" + S.SUF), S.ROOT / ("outputs/paper_state_info_v1/r34/r19" + S.SUF)):
        f = d / "results.csv"
        if f.exists() and not smoke:
            r = pd.read_csv(f); r = r[r.arm == arm]
            if len(r):
                return r.sort_values("pc").r2.to_numpy()
    return None


def score(arm, oof, T, chrom, bb):
    """rows: per target set (raw/std), variant, pc (1..10, 'mean'): R2 + CI; increments over the baseline (paired replicates)."""
    rows = []; rep = {}
    for ts, Y in T.items():
        for v, o in oof[ts].items():
            for j in range(K10):
                p, lo, hi, r = K.r2_ci_chrom(bb, Y[:, j], o[:, j], chrom); rep[ts, v, j] = (p, r)
                rows.append(dict(arm=arm, tset=ts, variant=v, pc=j + 1, metric="r2", value=p, ci_lo=lo, ci_hi=hi))
    for ts in T:
        for v in oof[ts]:
            m = np.mean([rep[ts, v, j][1] for j in range(K10)], 0); pt = np.mean([rep[ts, v, j][0] for j in range(K10)])
            rows.append(dict(arm=arm, tset=ts, variant=v, pc="mean", metric="r2", value=pt, ci_lo=np.percentile(m, 2.5), ci_hi=np.percentile(m, 97.5)))
            if v == "baseline":
                continue
            for j in list(range(K10)) + ["mean"]:
                if j == "mean":
                    d = np.mean([rep[ts, v, k][1] - rep[ts, "baseline", k][1] for k in range(K10)], 0); pt = np.mean([rep[ts, v, k][0] - rep[ts, "baseline", k][0] for k in range(K10)])
                else:
                    d = rep[ts, v, j][1] - rep[ts, "baseline", j][1]; pt = rep[ts, v, j][0] - rep[ts, "baseline", j][0]
                rows.append(dict(arm=arm, tset=ts, variant=v, pc=j + 1 if j != "mean" else "mean", metric="increment_over_baseline", value=pt,
                                 ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*")
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000); ap.add_argument("--kmax", type=int, default=4)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.kmax = 32, 3000, 3; a.arms = a.arms or ["deepcpg_dna_locus"]
    S.selfcheck(); od = S.outdir("r44", a.smoke); od25 = S.outdir("r25", a.smoke); U = S.universe(a.smoke)
    C = S.composition(U, a.kmax, od25); S.comp_selfcheck(C, a.kmax)
    z = np.load(S.outdir("r19", a.smoke) / "loadings.npz"); V = z["V"].astype(np.float64)
    ok = U.valid.to_numpy(); fold = U.fold.to_numpy(); fv = fold[ok]; chrom = U.chrom.to_numpy()[ok]
    mu, sd = U["mean"].to_numpy(), U.sd.to_numpy(); assert (sd[ok] > 0).all() and np.isfinite(V[ok]).all(), "sd must be positive on valid CpGs"
    print(f"SD min {sd[ok].min():.4g}, std loading abs max {np.abs(V[ok] / sd[ok, None]).max():.3g}", flush=True)
    Y = np.c_[V, np.where(ok[:, None], V / np.where(ok, sd, 1)[:, None], np.nan)]  # 10 raw + 10 standardised (loading / SD)
    F = np.c_[mu, mu * (1 - mu), sd]; Yv = Y[ok]
    f_bl = od / "baseline_oof.npz"
    if f_bl.exists():
        BF = {f: np.load(f_bl)[str(f)] for f in range(5)}
    else:
        t = time.time(); BF = R41.baseline_folds(F, Y, ok, fold); np.savez(f_bl, **{str(f): BF[f][ok].astype(np.float32) for f in BF}); print("baseline done", round(time.time() - t), "s", flush=True)
        BF = {f: np.load(f_bl)[str(f)] for f in range(5)}
    BF = {f: BF[f].astype(np.float64) for f in BF}  # rows = valid CpGs
    mz, sz = np.nan_to_num(mu), np.nan_to_num(sd)
    Bm = np.c_[SplineTransformer(n_knots=8, degree=3).fit(mz[ok, None]).transform(mz[:, None]), SplineTransformer(n_knots=8, degree=3).fit(sz[ok, None]).transform(sz[:, None]),
               mz * (1 - mz)].astype(np.float32)[ok]
    base = np.full(Yv.shape, np.nan)
    for f in range(5):
        base[fv == f] = BF[f][fv == f]
    bb = S.boot(); T = {"raw": Yv[:, :K10], "std": Yv[:, K10:]}
    arms = a.arms or [x for x in R41.ORDER if x in S.ARMS or x in S.ENCODE]
    for arm in [None] + arms:
        name = arm or "composition"; fcsv = od / f"arm_{name}.csv"
        if fcsv.exists():
            continue
        t0 = time.time(); store = X = None
        if arm:
            store = S.load_store(arm); X = store.load(U.cpg_idx.to_numpy())
        cache = (S.ROOT / ("outputs/paper_state_info_v1/r34/r25" + S.SUF)) if arm and arm.startswith("caduceus") and not a.smoke else od25
        oof = {v: np.full(Yv.shape, np.nan) for v in VARIANTS}; oof["baseline"] = base
        for f in range(5):
            Zv = (S.comp_design(C, U, f, a.pca_dim, a.n_fit, od25)[ok] if arm is None else S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, cache))[ok]); Bv = BF[f]
            te, o, _ = S.ridge_fold(Zv, Yv, fv, f); oof["embedding"][te] = o
            te, o, _ = S.ridge_fold(Zv, Yv - Bv, fv, f); oof["resid"][te] = Bv[te] + o
            te, o, _ = S.ridge_fold(np.c_[Zv, Bm], Yv, fv, f); oof["joint"][te] = o
            print(name, f"step {f + 1}/5", flush=True)
        o2 = {"raw": {v: x[:, :K10] for v, x in oof.items()}, "std": {v: x[:, K10:] for v, x in oof.items()}}
        R = pd.DataFrame(score(name, o2, T, chrom, bb)).assign(seconds=time.time() - t0)
        ref = r19_reference(name, a.smoke)
        if ref is not None:  # self-check: embedding probe on the raw loading = R19 per-PC R2
            mine = R[(R.tset == "raw") & (R.variant == "embedding") & (R.metric == "r2") & (R.pc != "mean")].sort_values("pc", key=lambda s: s.astype(int)).value.to_numpy()
            d = np.abs(mine - ref).max(); print(f"SELFCHECK {name}: max |R2 - R19| over 10 PCs {d:.4f}", "OK" if d <= 0.005 else "MISMATCH", flush=True)
            R["selfcheck_maxdiff"] = d
        R.to_csv(fcsv, index=False)
        print(name, "done in", round(time.time() - t0), "s; mean R2 raw/std", R[(R.variant == "embedding") & (R.metric == "r2") & (R.pc == "mean")].value.round(3).tolist(), flush=True)
    pd.concat([pd.read_csv(f) for f in sorted(od.glob("arm_*.csv"))]).to_csv(od / "results.csv", index=False)


if __name__ == "__main__":
    main()
