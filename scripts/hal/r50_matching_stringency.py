#!/usr/bin/env python3
"""R50: stringency of the R27 composition matching. The 43,787 kept pairs (top vs bottom SD tertile, 1:1 within chromosome, caliper = half of the
pairs with the smallest composition distance) are ranked by their matching distance; the pair AUROC of the saved R25 out-of-fold SD predictions is
recomputed on the closest 100/50/25/10% of them. No model is refitted. Per threshold: n pairs, balance (standardised mean differences), AUROC per arm
and arm minus composition on the same chromosome-bootstrap replicates (B=1000).
Outputs outputs/paper_state_info_v1/r50/{stringency.csv,balance.csv,summary.md}.   PYTHONPATH=scripts/hal python scripts/hal/r50_matching_stringency.py
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import r27_same_sequence_different_state as R27
import state_info_common as S

FRACS = (1.0, 0.5, 0.25, 0.10)


def match_with_distance(U, C, caliper_q=0.5):
    """R27.match_pairs, also returning each kept pair's matching distance."""
    sd, valid, chrom = U.sd.to_numpy(), U.valid.to_numpy(), U.chrom.to_numpy()
    lo_cut, hi_cut = np.quantile(sd[valid], [1 / 3, 2 / 3])
    Mf = np.c_[C[:, 4:20], C[:, -6:]]
    P = []
    for c in np.unique(chrom[valid]):
        hi = np.flatnonzero(valid & (chrom == c) & (sd >= hi_cut)); lo = np.flatnonzero(valid & (chrom == c) & (sd <= lo_cut))
        if len(hi) == 0 or len(lo) == 0:
            continue
        m, s = Mf[np.r_[hi, lo]].mean(0), Mf[np.r_[hi, lo]].std(0); s[s == 0] = 1
        d, j = cKDTree((Mf[lo] - m) / s).query((Mf[hi] - m) / s, k=min(20, len(lo)))
        d, j = d.reshape(len(hi), -1), j.reshape(len(hi), -1); used = set()
        for h in np.argsort(d[:, 0]):
            for dd, jj in zip(d[h], j[h]):
                if jj not in used:
                    used.add(jj); P.append((hi[h], lo[jj], dd)); break
    P = np.array(P); keep = P[:, 2] <= np.quantile(P[:, 2], caliper_q)
    return P[keep, 0].astype(int), P[keep, 1].astype(int), P[keep, 2]


def main():
    od = S.outdir("r50", False); r25 = S.outdir("r25", False); U = S.universe(); C = S.composition(U, 4, r25); bb = S.boot()
    h, l, d = match_with_distance(U, C)
    h0, l0, _ = R27.match_pairs(U, C); assert np.array_equal(h, h0) and np.array_equal(l, l0), "pairs differ from R27"  # self-check
    sd, chrom, valid = U.sd.to_numpy(), U.chrom.to_numpy(), U.valid.to_numpy()
    Cz = (C - C.mean(0)) / np.where(C.std(0) == 0, 1, C.std(0)); win = list(range(4, 20)) + list(range(C.shape[1] - 6, C.shape[1]))
    files = {p.name[4:-4]: p for p in r25.glob("oof_*.npz")}; cad = S.sib(od, "r34/r25") / "oof_caduceus_ph_locus.npz"
    if cad.exists(): files["caduceus_ph_locus"] = cad  # R58: absent in a run with the NTv3 2026 arms only
    score = {}
    for arm, p in files.items():
        z = np.load(p); assert np.array_equal(z["cpg_idx"], U.cpg_idx.to_numpy()[valid]); s = np.full(len(U), np.nan); s[valid] = z["oof"][:, 1]; score[arm] = s
    order = np.argsort(d, kind="stable"); rows, bal = [], []
    for fr in FRACS:
        k = order[:int(round(fr * len(d)))]; hh, ll, ch = h[k], l[k], chrom[h[k]]
        smd = np.abs(Cz[hh].mean(0) - Cz[ll].mean(0))
        bal.append(dict(frac=fr, n_pairs=len(k), max_distance=float(d[k].max()), smd_matched_max=float(smd[win].max()), smd_matched_mean=float(smd[win].mean()),
                        smd_all_max=float(smd.max()), smd_all_mean=float(smd.mean()), sd_high_mean=float(sd[hh].mean()), sd_low_mean=float(sd[ll].mean()),
                        n_chrom=len(np.unique(ch))))
        rep = {}
        for arm, s in score.items():
            con = (s[hh] > s[ll]) + 0.5 * (s[hh] == s[ll]); v, lo, hi, r = S.stat_ci(bb, ch, lambda w, con=con: S.weighted_mean(con, w)); rep[arm] = (v, r)
            rows.append(dict(frac=fr, n_pairs=len(k), arm=arm, family=S.FAMILY.get(arm, "composition"), pair_auroc=v, ci_lo=lo, ci_hi=hi))
        for row in rows[-len(score):]:
            dr = rep[row["arm"]][1] - rep["composition"][1]
            row.update(minus_composition=row["pair_auroc"] - rep["composition"][0], mc_lo=float(np.percentile(dr, 2.5)), mc_hi=float(np.percentile(dr, 97.5)))
    R, Bl = pd.DataFrame(rows), pd.DataFrame(bal)
    ref = pd.read_csv(S.sib(od, "r27") / "matched_pairs.csv").set_index("arm").pair_auroc
    full = R[R.frac == 1.0].set_index("arm").pair_auroc; common = ref.index.intersection(full.index)
    dmax = float((full[common] - ref[common]).abs().max()); print(f"SELFCHECK vs R27 at 100%: max |AUROC diff| {dmax:.2e}"); assert dmax < 1e-9
    R.to_csv(od / "stringency.csv", index=False); Bl.to_csv(od / "balance.csv", index=False)
    piv = R.pivot(index="arm", columns="frac", values="pair_auroc").sort_values(1.0, ascending=False).round(3)
    gap = R.assign(cell=lambda x: x.minus_composition.map("{:+.3f}".format) + " [" + x.mc_lo.map("{:.3f}".format) + ", " + x.mc_hi.map("{:.3f}".format) + "]").pivot(index="arm", columns="frac", values="cell").loc[piv.index]
    txt = ("# R50 matching stringency (R27 pairs, saved R25 OOF SD predictions)\n\nBalance per threshold (closest fraction of the 43,787 kept pairs):\n```\n" + Bl.round(4).to_string(index=False)
           + "\n```\nPair AUROC (high-SD CpG scored above its matched low-SD CpG):\n```\n" + piv.to_string() + "\n```\nArm minus composition, same pairs, paired chromosome bootstrap 95% CI:\n```\n" + gap.to_string() + "\n```\n")
    (od / "summary.md").write_text(txt); print(txt)


if __name__ == "__main__":
    main()
