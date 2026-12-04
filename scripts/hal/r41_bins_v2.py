#!/usr/bin/env python3
"""R41/R40 within-mean-bin analysis, v2 (the v1 metric, the global embedding probe scored inside a bin, is negative and not interpretable).
Per arm, target (sd; sd_resid, sd_tcga) and 10 equal-count bins of the training mean beta (same edges as v1):
  view A (from the saved R41 OOF, no refit): R2 inside the bin of the baseline (GBT on mu, mu(1-mu)) and of baseline + embedding (resid probe), and the increment with a paired chromosome-block CI;
  view B: embedding-alone ridge refitted within the bin (chromosome folds, inner-CV alpha), R2 on the bin's held-out CpGs.
Outputs bins_v2_<arm>.csv and bins_v2.csv in outputs/paper_state_info_v1/{r41 (sd), r40 (others)}. Needs r41/oof_<arm>.npz and r40/targets_N*.npz. No test split is read.
  python scripts/hal/r41_bins_v2.py [--arms a b]
"""
import argparse
import time

import numpy as np
import pandas as pd

import r41_r40_sd_vs_mean as R41
import state_info_cohort as K
import state_info_common as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="*"); ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000)
    a = ap.parse_args(); od41, od40 = S.outdir("r41", False), S.outdir("r40", False); U = S.universe(False)
    z = np.load(od40 / f"targets_N{len(U)}.npz"); Y = np.c_[U.sd.to_numpy(), z["sd_resid"], z["sd_tcga"]]; ok = U.valid.to_numpy() & np.isfinite(Y).all(1)
    Yv, chrom, fv, mu = Y[ok], U.chrom.to_numpy()[ok], U.fold.to_numpy()[ok], U["mean"].to_numpy()[ok]; fold = U.fold.to_numpy()
    edges = np.quantile(mu, np.linspace(0, 1, R41.NBIN + 1)); bi = np.minimum(np.searchsorted(edges, mu, side="right") - 1, R41.NBIN - 1)
    bb = S.boot(); C = S.composition(U, 4, S.outdir("r25", False))
    for arm in [None] + (a.arms or [x for x in R41.ORDER if x in S.ARMS or x in S.ENCODE]):
        name = arm or "composition"; fo = od41 / f"bins_v2_{name}.csv"
        if fo.exists():
            continue
        t0 = time.time(); o = np.load(od41 / f"oof_{name}.npz"); assert (o["cpg_idx"] == U.cpg_idx.to_numpy()[ok]).all(), "oof CpGs differ from the universe"
        rows = []
        for b in range(R41.NBIN):  # view A
            m = bi == b
            for t, tn in enumerate(R41.TARGETS):
                p0, l0, h0, r0 = K.r2_ci_chrom(bb, Yv[m, t], o["baseline"][m, t], chrom[m]); p1, l1, h1, r1 = K.r2_ci_chrom(bb, Yv[m, t], o["resid"][m, t], chrom[m])
                d = r1 - r0; base = dict(arm=name, target=tn, bin=b, mu_lo=edges[b], mu_hi=edges[b + 1], n=int(m.sum()))
                rows += [dict(base, view="A", variant="baseline", value=p0, ci_lo=l0, ci_hi=h0), dict(base, view="A", variant="resid", value=p1, ci_lo=l1, ci_hi=h1),
                         dict(base, view="A", variant="increment_resid_over_baseline", value=p1 - p0, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5))]
        store = X = None
        if arm:
            store = S.load_store(arm); X = store.load(U.cpg_idx.to_numpy())
        cache = (S.ROOT / ("outputs/paper_state_info_v1/r34/r25" + S.SUF)) if arm and arm.startswith("caduceus") else S.outdir("r25", False)
        pred = np.full(Yv.shape, np.nan)  # view B: refit inside each bin, OOF by chromosome fold
        for f in range(5):
            Zv = S.comp_design(C, U, f, a.pca_dim, a.n_fit, cache)[ok] if arm is None else S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, cache))[ok]
            for b in range(R41.NBIN):
                idx = np.flatnonzero(bi == b); te, p, _ = S.ridge_fold(Zv[idx], Yv[idx], fv[idx], f); pred[idx[te]] = p
            print(name, f"step {f + 1}/5", flush=True)
        for b in range(R41.NBIN):
            m = bi == b
            for t, tn in enumerate(R41.TARGETS):
                p, lo, hi, _ = K.r2_ci_chrom(bb, Yv[m, t], pred[m, t], chrom[m])
                rows.append(dict(arm=name, target=tn, bin=b, mu_lo=edges[b], mu_hi=edges[b + 1], n=int(m.sum()), view="B", variant="embedding_refit_in_bin", value=p, ci_lo=lo, ci_hi=hi))
        R = pd.DataFrame(rows); R[R.target != "sd"].to_csv(od40 / f"bins_v2_{name}.csv", index=False); R[R.target == "sd"].to_csv(fo, index=False)  # r41 file last = done marker
        print(name, "done in", round(time.time() - t0), "s", flush=True)
    for od in (od41, od40):
        pd.concat([pd.read_csv(f) for f in sorted(od.glob("bins_v2_*.csv")) if f.name != "bins_v2.csv"]).to_csv(od / "bins_v2.csv", index=False)


if __name__ == "__main__":
    main()
