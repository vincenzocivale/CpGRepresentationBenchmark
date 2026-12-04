#!/usr/bin/env python3
"""R27 same sequence, different state.

(i) CpGs inside young repeat copies (AluY, AluS low divergence, L1HS+L1PA2-5; UCSC hg38 rmsk): ridge probe (chromosome CV) of train-patient mean
    beta and SD from the embedding within each family, versus baselines from the element's own composition, the +-5 kb flanks and the 2 kb
    composition of R25. (ii) composition-matched pairs: CpGs of the top vs bottom SD tertile matched 1:1 within chromosome by nearest neighbour
    on composition (dinucleotides + GC/CpG o/e at 200 bp, 1 kb, 5 kb); pairwise AUROC of the R25 SD-probe scores (needs R25 run first).
Outputs outputs/paper_state_info_v1/r27/{within_family,matched_pairs}.csv + summary.md.   python scripts/hal/r27_same_sequence_different_state.py [--smoke]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import state_info_common as S


def cv(make, Y, folds):
    """Pooled out-of-fold ridge predictions; make(f) -> design matrix (rows aligned with Y) for outer fold f."""
    oof = np.full(Y.shape, np.nan)
    for f in range(5):
        te, o, _ = S.ridge_fold(make(f), Y, folds, f)
        oof[te] = o
    return oof


def element_features(E, uel):
    from pyfaidx import Fasta
    fa = Fasta(str(S.FASTA), as_raw=True, sequence_always_upper=True)
    seqs, fl = [], []
    for i in uel:
        e = E.loc[i]; s, en = int(e.start), int(e.end)
        seqs.append(str(fa[e.chrom][s:en])); L, R = str(fa[e.chrom][max(s - 5000, 0):s]), str(fa[e.chrom][en:en + 5000])
        fl.append([*S.gc_oe(L), L.count("CG") / max(len(L), 1), *S.gc_oe(R), R.count("CG") / max(len(R), 1)])
    own = np.c_[np.concatenate([S.B.kmer_frequencies(seqs, k) for k in (1, 2, 3)], axis=1),
                [[np.log(len(q)), *S.gc_oe(q), q.count("CG") / len(q)] for q in seqs]]
    return own.astype(np.float32), np.array(fl, np.float32)


def within_family(U, C, E, elem, arms, a, od, bb):
    ids, fold, chrom = U.cpg_idx.to_numpy(), U.fold.to_numpy(), U.chrom.to_numpy()
    rows = []
    for fam, Ef in E.groupby("family"):
        idx = np.flatnonzero(np.isin(elem, Ef.index) & U.valid.to_numpy())
        counts = Ef.rep.value_counts().to_dict(); nsub = pd.Series(E.rep[elem[idx]]).value_counts().to_dict()
        if len(idx) < a.min_n or np.bincount(fold[idx], minlength=5).min() < 5:
            print("skip family (too few CpGs for chromosome CV):", fam, len(idx), nsub, flush=True)
            rows.append(dict(family=fam, arm="-", variant="not_evaluable", target="-", n=len(idx), r2=np.nan, ci_lo=np.nan, ci_hi=np.nan, detail=str(nsub)))
            continue
        uel, inv = np.unique(elem[idx], return_inverse=True)
        own, fl = (m[inv] for m in element_features(E, uel))
        Y, fo, ch = U[["mean", "sd"]].to_numpy()[idx], fold[idx], chrom[idx]
        designs = {"element_own": lambda f: own, "flank_5kb": lambda f: fl, "comp_2kb": lambda f: S.comp_design(C, U, f, a.pca_dim, a.n_fit, S.sib(od, "r25"), idx),
                   "element+flank": lambda f: np.c_[own, fl]}
        for arm in arms:
            store = S.load_store(arm); X = store.load(ids[idx])
            Z = {f: S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, S.sib(od, "r25"))) for f in range(5)}
            designs[arm] = lambda f, Z=Z: Z[f]
            designs[arm + "+element+flank"] = lambda f, Z=Z: np.c_[Z[f], own, fl]
        for name, make in designs.items():
            oof = cv(make, Y, fo)
            for t, tn in enumerate(("mean_beta", "sd_beta")):
                r2, lo, hi, _ = S.r2_ci(bb, Y[:, t], oof[:, t], ch)
                rows.append(dict(family=fam, arm=name, variant="probe", target=tn, n=len(idx), r2=r2, ci_lo=lo, ci_hi=hi, detail=str(nsub)))
        print("family", fam, "done", len(idx), flush=True)
    return pd.DataFrame(rows)


def match_pairs(U, C, caliper_q=0.5):
    """1:1 greedy nearest-neighbour matching (top vs bottom SD tertile) within chromosome on composition; no outcome used."""
    sd, valid, chrom = U.sd.to_numpy(), U.valid.to_numpy(), U.chrom.to_numpy()
    lo_cut, hi_cut = np.quantile(sd[valid], [1 / 3, 2 / 3])
    Mf = np.c_[C[:, 4:20], C[:, -6:]]  # dinucleotide frequencies + GC / CpG o/e at 200 bp, 1 kb, 5 kb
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
    return P[keep, 0].astype(int), P[keep, 1].astype(int), (lo_cut, hi_cut)


def matched_pairs(U, C, arms, od, bb):
    h, l, (lo_cut, hi_cut) = match_pairs(U, C)
    sd, chrom = U.sd.to_numpy(), U.chrom.to_numpy()
    Cz = (C - C.mean(0)) / np.where(C.std(0) == 0, 1, C.std(0))
    smd = np.abs(Cz[h].mean(0) - Cz[l].mean(0))  # standardised mean difference after matching
    assert smd[-6:].max() < 0.3, f"matching failed to balance the window features: {smd[-6:]}"
    sel = np.flatnonzero(U.valid.to_numpy() & ((sd >= hi_cut) | (sd <= lo_cut))); ys = sd[sel] >= hi_cut
    rows = []
    for arm in ["composition"] + arms:
        z = np.load(S.sib(od, "r25") / (f"oof_{arm}.npz")); s = np.full(len(U), np.nan)
        assert np.array_equal(z["cpg_idx"], U.cpg_idx.to_numpy()[U.valid.to_numpy()])
        s[U.valid.to_numpy()] = z["oof"][:, 1]  # OOF between-sample SD predicted from the embedding (or composition)
        con = (s[h] > s[l]) + 0.5 * (s[h] == s[l])
        v, lo, hi, _ = S.stat_ci(bb, chrom[h], lambda w: S.weighted_mean(con, w))
        plan = S.RankPlan(s[sel]); u, ulo, uhi, _ = S.stat_ci(bb, chrom[sel], lambda w: S.weighted_auroc(plan, ys, w))
        rows.append(dict(arm=arm, family=S.FAMILY.get(arm, "composition"), context_bp=S.ARMS.get(arm, np.nan), n_pairs=len(h),
                         pair_auroc=v, ci_lo=lo, ci_hi=hi, auroc_unmatched_tertiles=u, un_ci_lo=ulo, un_ci_hi=uhi,
                         max_smd_window_features=smd[-6:].max(), max_smd_all=smd.max(), sd_lo_cut=lo_cut, sd_hi_cut=hi_cut))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*"); ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000); ap.add_argument("--min-n", type=int, default=150)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.min_n, a.kmax = 32, 3000, 20, 3
    od = S.outdir("r27", a.smoke); r25 = S.outdir("r25", a.smoke)
    arms = a.arms or sorted(p.name[4:-4] for p in r25.glob("oof_*.npz") if p.name != "oof_composition.npz")
    assert arms, "run R25 first (oof_<arm>.npz files)"
    U = S.universe(a.smoke); C = S.composition(U, a.kmax, r25); S.comp_selfcheck(C, a.kmax); bb = S.boot()
    E = S.rmsk_young(); elem = S.assign_elements(U, E)
    assert (E.chrom.iloc[elem[elem >= 0]].to_numpy() == U.chrom.to_numpy()[elem >= 0]).all()  # self-check: assigned element is on the CpG's chromosome
    print("young-element CpGs in the universe:", pd.Series(E.family[elem[elem >= 0]]).value_counts().to_dict(), flush=True)
    W = within_family(U, C, E, elem, arms, a, od, bb); W["context_bp"] = W.arm.str.split("+").str[0].map(S.ARMS)
    W.to_csv(od / "within_family.csv", index=False)
    Pm = matched_pairs(U, C, arms, od, bb); Pm.to_csv(od / "matched_pairs.csv", index=False)
    (od / "summary.md").write_text(
        "# R27 same sequence, different state\n\n## (i) within young repeat families (R2, chromosome-held-out)\n\n```\n"
        + W[W.variant == "probe"].pivot_table(index=["family", "arm"], columns="target", values="r2").round(3).to_string()
        + "\n```\n\n## (ii) composition-matched pairs, SD-probe pairwise AUROC\n\n```\n"
        + Pm[["arm", "family", "context_bp", "n_pairs", "pair_auroc", "ci_lo", "ci_hi", "auroc_unmatched_tertiles", "max_smd_window_features"]].round(3).to_string(index=False) + "\n```\n")
    print((od / "summary.md").read_text())


if __name__ == "__main__":
    main()
