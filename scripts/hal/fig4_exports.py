#!/usr/bin/env python3
"""Data exports for the redesigned Fig. 4 (extraction only, reuses R19/R35 outputs and code).
1. axis{1,2}_heatmap.csv (long: patient, cpg_idx, beta) + _meta.csv (patients: score, GDC project) + _cpg_meta.csv (CpGs: loading, island, chrom):
   60 highest + 60 lowest training-loading CpGs x 200 training patients at evenly spaced ranks of the axis score.
2. loadings_pred.csv: true and chromosome-held-out OOF loading (R19 ridge / R31 trees, refitted: R19 saved no OOF) on 20,000 random CpGs, axes 1-2.
Outputs outputs/paper_state_info_v1/fig4_exports/.   python scripts/hal/fig4_exports.py"""
import argparse
import os
from types import SimpleNamespace

os.environ["CPG_TYPES_TARGET"] = "1"  # keep TARGET-xx projects (default maps them to NA)
import numpy as np
import pandas as pd

import r19_covariation_probe as R19
import r31_nonlinear_sequence_baseline as R31
import state_info_cohort as K
import state_info_common as S

ARMS = ["alphagenome_locus", "ntv3_pre_latent_native", "cpgpt_large_locus"]
NT26 = os.environ.get("R58_NTV3_2026") == "1"  # R58: only the OOF loading predictions of the NTv3 2026 arms (axis heatmaps are arm-independent, not redone)
if NT26: ARMS = ["ntv3_v2_pre", "ntv3_v2_post"]
N_PAT, N_TOP, N_SUB, AXES = 200, 60, 20000, (1, 2)


def main():
    od = S.outdir("fig4_exports", False); U = S.universe(); ids, valid, fold = U.cpg_idx.to_numpy(), U.valid.to_numpy(), U.fold.to_numpy()
    z = np.load(S.OUT / "r19/loadings.npz"); full = pd.read_parquet(S.ROOT / "outputs/encode_atlas_v1/loci.parquet", columns=["cpg_idx"]).cpg_idx.sort_values().to_numpy()
    assert len(z["V"]) == len(full) and (full == ids).all(), "loadings are not in the sorted-universe order"
    V = z["V"][:, :max(AXES)].astype(np.float64)
    sc = np.load(S.OUT / "r35/scores_train.npz"); scores, train = sc["scores"], sc["rows"]; types = K.tumour_types()
    cov = pd.read_parquet(S.ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx").reindex(ids)
    h5cpg = K.h5_cpg(); o = np.argsort(h5cpg); cols_all = o[np.searchsorted(h5cpg[o], ids)]; assert (h5cpg[cols_all] == ids).all()
    # ---- 1. heatmaps
    for ax in ([] if NT26 else AXES):
        j = ax - 1; vv = np.where(valid, V[:, j], np.nan); order = np.argsort(vv)  # NaN last
        nv = int(valid.sum()); sel = np.r_[order[:N_TOP], order[nv - N_TOP:nv]]  # lowest then highest loading among valid CpGs
        pi = np.argsort(scores[:, j])[np.round(np.linspace(0, len(train) - 1, N_PAT)).astype(int)]; prow = train[pi]  # patients at 200 evenly spaced score ranks
        srt = np.argsort(prow); rows_sorted = prow[srt]; Bm = np.full((N_PAT, len(sel)), np.nan, np.float32)
        for r, x in K.beta_rows(rows_sorted, cols_all[sel]):
            Bm[np.searchsorted(rows_sorted, r)] = x
        Bm = Bm[np.argsort(srt)]  # back to score-rank order
        long = pd.DataFrame({"patient_row": np.repeat(prow, len(sel)), "cpg_idx": np.tile(ids[sel], N_PAT), "beta": Bm.ravel()})
        long.to_csv(od / f"axis{ax}_heatmap.csv", index=False, float_format="%.4f")
        pd.DataFrame({"patient_row": prow, "score_rank": np.arange(N_PAT), f"score_pc{ax}": scores[pi, j], "project_gdc": types[prow]}).to_csv(od / f"axis{ax}_heatmap_meta.csv", index=False)
        pd.DataFrame({"cpg_idx": ids[sel], "chrom": U.chrom.to_numpy()[sel], "loading": V[sel, j], "side": ["low"] * N_TOP + ["high"] * N_TOP,
                      "in_island": np.where(cov.context.to_numpy()[sel] == "island", "yes", "no")}).to_csv(od / f"axis{ax}_heatmap_cpg_meta.csv", index=False)
        print(f"axis {ax}: {len(prow)} patients x {len(sel)} CpGs, beta NaN {np.isnan(Bm).mean():.3f}", flush=True)
    # ---- 2. OOF loadings (refit as R19)
    od25, od31 = S.outdir("r25", False), S.outdir("r31", False); Vv = V[valid][:, [a - 1 for a in AXES]]; fv = fold[valid]; chrom = U.chrom.to_numpy()[valid]; oofs = {}
    for arm in ARMS:
        store = S.load_store(arm); X = store.load(ids); oof = np.full(Vv.shape, np.nan)
        for f in range(5):
            Z = S.project(X, S.pca_fold(arm, store, U, f, 512, 60000, od25))[valid]; te, o_, _ = S.ridge_fold(Z, Vv, fv, f); oof[te] = o_; print(arm, f"step {f + 1}/5", flush=True)
        oofs[arm] = oof; del X
    a = SimpleNamespace(n_train=100_000, max_iter=300, max_features=0.2); C5 = S.composition(U, 5, od31)[valid]; oof = np.full(Vv.shape, np.nan); n = 0
    for f in range(5):
        te = np.flatnonzero(fv == f)
        for k in range(len(AXES)):
            oof[te, k] = R31.fit_predict(C5, Vv[:, k], fv, [f], te, a); n += 1; print(f"trees step {n}/{5 * len(AXES)}", flush=True)
    oofs["trees_kmer"] = oof
    r19 = pd.read_csv(S.OUT / S.name("r19") / "results.csv"); sub = np.sort(np.random.default_rng(2026).choice(len(Vv), N_SUB, replace=False)); rows = []
    r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()  # noqa: E731
    for k, ax in enumerate(AXES):
        d = pd.DataFrame({"cpg_idx": ids[valid][sub], "chrom": chrom[sub], "axis": ax, "true_loading": Vv[sub, k]})
        for arm, p in oofs.items():
            d[f"pred_{arm}"] = p[sub, k]
            rr = r19[(r19.arm == arm) & (r19.pc == ax)].r2; ref = rr.iloc[0] if len(rr) else np.nan; full_r2 = r2(Vv[:, k], p[:, k])
            rows.append(dict(axis=ax, arm=arm, r2_full=full_r2, r2_r19=ref, abs_diff=abs(full_r2 - ref), r2_subsample=r2(Vv[sub, k], p[sub, k])))
        rows_d = d; (rows_d.to_csv(od / "loadings_pred.csv", index=False, float_format="%.6g") if k == 0 else rows_d.to_csv(od / "loadings_pred.csv", mode="a", header=False, index=False, float_format="%.6g"))
    chk = pd.DataFrame(rows); chk.to_csv(od / "r2_check.csv", index=False); print(chk.round(4).to_string(index=False))
    assert chk.abs_diff.max() < 0.01, "R2 on the full set does not reproduce r19/results.csv"


if __name__ == "__main__":
    main()
