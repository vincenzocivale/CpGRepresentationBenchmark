#!/usr/bin/env python3
"""Locus-intrinsic vs inter-individual decomposition of the reconstruction gain over the locus prior.

Uses the saved per-entry validation predictions (seen / mask 0.50) of finished TCGA masking runs; no retraining, no test split.
Per run, entries are grouped by locus (target_matrix_column). With e = prediction - target and n_l entries per locus:
    MSE = (1/N) sum_l n_l * mean_l(e)^2   [between-locus: locus-level offset, intrinsic]
        + (1/N) sum_l sum_i (e_li - mean_l(e))^2   [within-locus: patient-to-patient deviation]
The same split is applied to the prior (prior_prediction), so gain = MSE_prior - MSE = gain_between + gain_within exactly.
INVALID (degenerate, ~2.6 masked entries per locus): superseded by run_locus_oracle.py.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/locus_vs_individual"
ARMS = ["deepcpg_dna_locus", "cpgpt_large_locus", "ntv3_pre_latent_native", "ntv3_post_latent_native", "regulatory_raw2492",
        "alphagenome_locus", "enformer_latent_native", "sei_latent_native", "regulatory_histone_dnase"]
SEEDS = (17, 42, 97)
NBOOT = 200


def find(arm, seed):
    pat = f"outputs/*/benchmark/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz"
    pat2 = f"outputs/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz"
    hits = sorted(glob.glob(str(ROOT / pat)) + glob.glob(str(ROOT / pat2)))
    hits = [h for h in hits if "verify_" not in h]
    return hits[-1] if hits else None


def parts(err, col_inv, nloc, w=None):
    """Return (between, within) MSE contributions; w = per-entry weights (bootstrap) or None."""
    w = np.ones_like(err) if w is None else w
    n = np.bincount(col_inv, w, nloc)
    s1 = np.bincount(col_inv, w * err, nloc)
    s2 = np.bincount(col_inv, w * err * err, nloc)
    N = w.sum()
    ok = n > 0
    between = (s1[ok] ** 2 / n[ok]).sum() / N
    total = s2.sum() / N
    return between, total - between


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    rows, boot = [], {}
    ref_layout = {}
    for arm in ARMS:
        for seed in SEEDS:
            f = find(arm, seed)
            if f is None:
                print("missing", arm, seed)
                continue
            z = np.load(f)
            pred, tgt, pri, col, sidx = (z[k] for k in ("prediction", "target", "prior_prediction", "target_matrix_column", "sample_index"))
            ok = np.isfinite(pred) & np.isfinite(tgt) & np.isfinite(pri)
            key = (seed, sidx.tobytes(), col.tobytes())
            if seed in ref_layout:
                assert ref_layout[seed] == key, f"entry layout differs across arms for seed {seed} ({arm}); not paired"
            ref_layout[seed] = key
            uc, inv = np.unique(col[ok], return_inverse=True)
            em, ep = (pred - tgt)[ok], (pri - tgt)[ok]
            bm, wm = parts(em, inv, len(uc))
            bp, wp = parts(ep, inv, len(uc))
            # within-locus correlation of predicted vs observed deviation from the prior, after removing locus means
            dp, do = (pred - pri)[ok], (tgt - pri)[ok]
            n = np.bincount(inv); cnt = n[inv]
            dpc = dp - np.bincount(inv, dp)[inv] / cnt
            doc = do - np.bincount(inv, do)[inv] / cnt
            wr2 = 1 - ((doc - dpc) ** 2).sum() / (doc ** 2).sum()
            rows.append(dict(arm=arm, seed=seed, mse=bm + wm, prior_mse=bp + wp, between=bm, within=wm, prior_between=bp, prior_within=wp,
                             gain=bp + wp - bm - wm, gain_between=bp - bm, gain_within=wp - wm,
                             skill_between=1 - bm / bp, skill_within=1 - wm / wp, within_r2_centered=wr2, n_loci=len(uc), n=int(ok.sum())))
            # patient bootstrap (rows of the panel matrix are patient x panel draws; resample patients)
            pid = np.broadcast_to(sidx[:, None], pred.shape)[ok]
            boot.setdefault((arm, seed), (em, ep, inv, len(uc), pid))
    df = pd.DataFrame(rows)
    df["gain_within_share"] = df.gain_within / df.gain
    df.to_csv(OUT / "decomposition_runs.csv", index=False)
    g = df.groupby("arm")
    agg = g[["mse", "prior_mse", "gain", "gain_between", "gain_within", "gain_within_share", "skill_between", "skill_within", "within_r2_centered"]].mean()
    agg["n_seeds"] = g.size()
    agg = agg.loc[[a for a in ARMS if a in agg.index]]
    agg.to_csv(OUT / "decomposition_arms.csv")
    print(agg.round(5).to_string())

    # patient-level bootstrap, seeds averaged, paired across arms
    pats = np.unique(next(iter(boot.values()))[4])
    B = {a: [] for a in ARMS if (a, SEEDS[0]) in boot}
    for _ in range(NBOOT):
        cnt = dict(zip(pats, rng.multinomial(len(pats), np.ones(len(pats)) / len(pats))))
        for a in B:
            gb = gw = 0.0
            for s in SEEDS:
                if (a, s) not in boot:
                    continue
                em, ep, inv, nl, pid = boot[(a, s)]
                w = np.array([cnt[p] for p in pats])[np.searchsorted(pats, pid)].astype(np.float64)
                bm, wm = parts(em, inv, nl, w); bp, wp = parts(ep, inv, nl, w)
                gb += (bp - bm) / len(SEEDS); gw += (wp - wm) / len(SEEDS)
            B[a].append((gb, gw))
    B = {a: np.array(v) for a, v in B.items()}
    C = []
    for a in B:
        for r in B:
            if a == r:
                continue
            d = B[a] - B[r]
            for j, comp in enumerate(("between", "within")):
                C.append(dict(contrast=f"{a} - {r}", component=comp, delta_gain=d[:, j].mean(), ci_lo=np.percentile(d[:, j], 2.5), ci_hi=np.percentile(d[:, j], 97.5)))
    pd.DataFrame(C).to_csv(OUT / "contrasts.csv", index=False)
    print("bootstrap done")


main()
