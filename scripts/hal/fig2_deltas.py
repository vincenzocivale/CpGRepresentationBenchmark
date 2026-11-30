#!/usr/bin/env python3
"""Fig. 2 deltas with paired chromosome-block bootstrap CIs (S.boot(): 22 autosomes, 1000 draws, seed 17). Training-patient probes only; no test split.
(a) R2(R25 embedding probe, mean beta) - R2(R31 trees_recal, mean beta); OOF of R25 saved, R31 trees_recal OOF rebuilt from the cached tree columns (ridge on 1 feature).
(b) mean over the 10 equal-count mean-beta bins of [R2(resid) - R2(baseline)] of sd (R41 view A, saved OOF), arm minus composition; whole statistic bootstrapped, paired.
Output: outputs/paper_state_info_v1/fig2_deltas/deltas.csv.   python scripts/hal/fig2_deltas.py
"""
import types

import numpy as np
import pandas as pd

import r31_nonlinear_sequence_baseline as R31
import r41_r40_sd_vs_mean as R41
import state_info_cohort as K
import state_info_common as S

ARMS = ["enformer_latent_native", "sei_latent_native", "alphagenome_locus", "ntv3_post_latent_native", "regulatory_raw2492",
        "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "caduceus_ph_locus"]


def main():
    U = S.universe(False); bb = S.boot(); od = S.OUT / "fig2_deltas"; od.mkdir(exist_ok=True); rows = []
    valid = U.valid.to_numpy(); chrom, fold = U.chrom.to_numpy()[valid], U.fold.to_numpy()[valid]; Y = U[["mean", "sd", "rt"]].to_numpy(np.float64)[valid]; ids = U.cpg_idx.to_numpy()[valid]
    col = R31.tree_columns(None, Y, fold, types.SimpleNamespace(), S.OUT / "r31")  # all fits cached: C is never touched
    tr = R31.stack_oof(None, col, Y, fold, 0); pt, lt, ht, rt = K.r2_ci_chrom(bb, Y[:, 0], tr, chrom)
    print("trees_recal", pt)
    for arm in ARMS:
        p = (S.ROOT / "outputs/paper_state_info_v1/r34/r25" if arm.startswith("caduceus") else S.OUT / "r25") / f"oof_{arm}.npz"; o = np.load(p)
        assert (o["cpg_idx"] == ids).all(); pa, _, _, ra = K.r2_ci_chrom(bb, Y[:, 0], o["oof"][:, 0], chrom); d = ra - rt
        rows.append(dict(panel="a", arm=arm, value=pa - pt, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), n_boot=len(d)))
    # panel b: same universe, edges and bins as r41_bins_v2.py (target sd = column 0)
    od41, od40 = S.outdir("r41", False), S.outdir("r40", False); z = np.load(od40 / f"targets_N{len(U)}.npz")
    Yb = np.c_[U.sd.to_numpy(), z["sd_resid"], z["sd_tcga"]]; ok = valid & np.isfinite(Yb).all(1); y, ch, mu = Yb[ok, 0], U.chrom.to_numpy()[ok], U["mean"].to_numpy()[ok]
    edges = np.quantile(mu, np.linspace(0, 1, R41.NBIN + 1)); bi = np.minimum(np.searchsorted(edges, mu, side="right") - 1, R41.NBIN - 1)
    def inc(name):
        o = np.load(od41 / f"oof_{name}.npz"); assert (o["cpg_idx"] == U.cpg_idx.to_numpy()[ok]).all()
        reps = [K.r2_ci_chrom(bb, y[bi == b], o["resid"][bi == b, 0], ch[bi == b])[3] - K.r2_ci_chrom(bb, y[bi == b], o["baseline"][bi == b, 0], ch[bi == b])[3] for b in range(R41.NBIN)]
        pts = [K.r2_ci_chrom(bb, y[bi == b], o["resid"][bi == b, 0], ch[bi == b])[0] - K.r2_ci_chrom(bb, y[bi == b], o["baseline"][bi == b, 0], ch[bi == b])[0] for b in range(R41.NBIN)]
        return np.mean(pts), np.mean(reps, 0)
    pc, rc = inc("composition"); print("composition", pc)
    for arm in ARMS:
        pa, ra = inc(arm); d = ra - rc
        rows.append(dict(panel="b", arm=arm, value=pa - pc, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), n_boot=len(d)))
    D = pd.DataFrame(rows); D.to_csv(od / "deltas.csv", index=False); print(D.round(4).to_string())


if __name__ == "__main__":
    main()
