#!/usr/bin/env python3
"""R35 atlas of co-variation axes: what is each of the top-10 axes along which TCGA tumours vary in methylation (the training-patient sample PCs of R19), and who knows it?

Per PC k (CpG loading V[:, k] and training-patient scores, both from R19 / recomputed from its cached V):
  CpG side     every ENCODE peak track (4,165-track store of R26, tracks with >= min_pos positives): d = (mean loading in peaks - outside) / SD of the loading, and AUROC of
               the loading for peak membership, chromosome block bootstrap CIs; aggregated by mark/target and by biosample (raw and mark-adjusted); genomic annotations of
               error_anatomy_genomic.py (PMD fraction, replication timing, CpG-island context, TSS distance, CpG density, GC) + train mean beta / SD (Spearman rho or d);
               variance of the loading explained by mark families (ridge on per-family features, chromosome-held-out R2: alone, all together, and dropping one family).
  Sample side  mean training-patient score per tumour type (bootstrap CI over patients), eta2 of tumour type.
  Representation side  R2 per PC of each arm, joined from R19 (and R34 Caduceus) results.csv; nothing is refitted.
Outputs outputs/paper_state_info_v1/r35/: per_pc_table.csv, track_level.csv, by_target.csv, by_biosample.csv, annotations.csv, family_r2.csv, tumour_scores.csv, arm_r2.csv, summary.md.
Labels of summary.md come from r35/labels.yaml ({pc: text}) when present (written by hand after reading the evidence).   python scripts/hal/r35_axis_atlas.py [--smoke]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.stats import rankdata

import r26_chromatin_decodability as R26
import state_info_cohort as K
import state_info_common as S

# shortcut: bootstrap AUROC / Spearman use the GLOBAL ranks of the loading (the point estimate is the exact AUROC / rho); a resample re-uses them instead of re-ranking
# shortcut: families with > cap tracks enter the family ridge as a per-fold PCA (cap dims, fitted on <= 60k training-chromosome rows); mix of marks inside a family is not resolved
# shortcut: scores of training patients are recomputed from the cached R19 V with the train-patient mean beta (missing = 0), not read from R19 (which did not save them)
CANON = ["H3K27me3", "H3K36me3", "H3K9me3", "H3K4me3", "H3K4me1", "H3K27ac", "DNase", "CTCF", "REST", "NRF1", "EZH2", "SUZ12"]
HIST_FAM = CANON[:6]
S2F = ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native"]
ARM_GROUPS = {"S2F": S2F, "ENCODE measured": ["regulatory_raw2492", "regulatory_histone_dnase_v1"], "NTv3-pre": ["ntv3_pre_latent_native"], "Caduceus": ["caduceus_ph_locus"],
              "CpGPT": ["cpgpt_large_locus"], "DeepCpG": ["deepcpg_dna_locus"], "composition": ["composition"], "trees": ["trees_kmer"]}
CI = (2.5, 97.5)


def pc_names(k):
    return [f"PC{j + 1}" for j in range(k)]


# ------------------------------------------------------------------ CpG side: association engine (chromosome block bootstrap from per-chromosome sums)
def _blocks(chrom, bb):
    return S.block_index(chrom, bb.names).astype(int)


def assoc(V, Yb, chrom, bb):
    """d and AUROC of every binary column of Yb (sparse n x T) against every column of V (n x k). Returns point (d, auc) (T, k) and replicates (B, T, k) float32."""
    n_, k = V.shape; T = Yb.shape[1]; nb = len(bb.names); blk = _blocks(chrom, bb)
    R = (rankdata(V, axis=0) - 0.5) / n_; Yb = sparse.csr_matrix(Yb, dtype=np.float32)
    n1, S1, R1 = np.zeros((nb, T)), np.zeros((nb, T, k)), np.zeros((nb, T, k)); n, Sv, SSv, Rv = np.zeros(nb), np.zeros((nb, k)), np.zeros((nb, k)), np.zeros((nb, k))
    for c in range(nb):
        m = blk == c; Yc = Yb[m]; Vc, Rc = V[m], R[m]
        n1[c] = np.asarray(Yc.sum(0)).ravel(); S1[c] = Yc.T @ Vc; R1[c] = Yc.T @ Rc
        n[c], Sv[c], SSv[c], Rv[c] = m.sum(), Vc.sum(0), (Vc ** 2).sum(0), Rc.sum(0)

    def est(w):  # w (B, nb) chromosome multiplicities
        N1, N = w @ n1, w @ n; s1, r1 = np.tensordot(w, S1, (1, 0)), np.tensordot(w, R1, (1, 0)); sv, ssv, rv = w @ Sv, w @ SSv, w @ Rv; N0 = N[:, None] - N1
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.sqrt(ssv / N[:, None] - (sv / N[:, None]) ** 2)
            d = (s1 / N1[..., None] - (sv[:, None] - s1) / N0[..., None]) / sd[:, None]
            auc = 0.5 + r1 / N1[..., None] - (rv[:, None] - r1) / N0[..., None]
        return d, auc
    d0, a0 = (x[0] for x in est(np.ones((1, nb))))
    rep = [est(bb.mult[s:s + 100]) for s in range(0, bb.n_boot, 100)]
    return d0, a0, np.concatenate([r[0] for r in rep]).astype(np.float32), np.concatenate([r[1] for r in rep]).astype(np.float32)


def spearman(V, A, chrom, bb):
    """Spearman rho of every column of A (n x a) with every column of V (n x k): point (a, k) and replicates (B, a, k), same chromosome bootstrap."""
    n_, k = V.shape; a = A.shape[1]; nb = len(bb.names); blk = _blocks(chrom, bb)
    R, Ra = (rankdata(V, axis=0) - 0.5) / n_, (rankdata(A, axis=0) - 0.5) / n_
    n, sR, sRR, sA, sAA, sRA = np.zeros(nb), np.zeros((nb, k)), np.zeros((nb, k)), np.zeros((nb, a)), np.zeros((nb, a)), np.zeros((nb, a, k))
    for c in range(nb):
        m = blk == c; n[c] = m.sum(); sR[c], sRR[c], sA[c], sAA[c], sRA[c] = R[m].sum(0), (R[m] ** 2).sum(0), Ra[m].sum(0), (Ra[m] ** 2).sum(0), Ra[m].T @ R[m]

    def rho(w):
        N = (w @ n)[:, None]; r, rr, aa_, aa2, ra = w @ sR, w @ sRR, w @ sA, w @ sAA, np.tensordot(w, sRA, (1, 0))
        cov = ra / N[..., None] - (aa_ / N)[:, :, None] * (r / N)[:, None, :]
        return cov / np.sqrt(((aa2 / N - (aa_ / N) ** 2)[:, :, None]) * ((rr / N - (r / N) ** 2)[:, None, :]))
    return rho(np.ones((1, nb)))[0], rho(bb.mult)


def agg(point, rep, idx):
    """Mean over tracks idx of the effect: (point (k,), lo (k,), hi (k,)); CI from the per-replicate mean."""
    r = np.nanmean(rep[:, idx], 1)
    return np.nanmean(point[idx], 0), np.nanpercentile(r, CI[0], axis=0), np.nanpercentile(r, CI[1], axis=0)


# ------------------------------------------------------------------ CpG side: variance of the loading explained by mark families
def _reduce(X, fold, f, cap, n_fit):
    if X.shape[1] <= cap:
        return X.astype(np.float32)
    import torch
    rows = np.sort(np.random.default_rng(2000 + f).choice(np.flatnonzero(fold != f), n_fit, replace=False)) if (fold != f).sum() > n_fit else np.flatnonzero(fold != f)
    torch.manual_seed(17); Xt = torch.from_numpy(X[rows].astype(np.float32)); m = Xt.mean(0)
    Vp = torch.pca_lowrank(Xt - m, q=min(cap + 16, Xt.shape[1]), center=False, niter=4)[2][:, :cap].numpy()
    return ((X - m.numpy()) @ Vp).astype(np.float32)


def family_r2(F, Vv, fold, chrom, bb, cap=64, n_fit=60000):
    """Chromosome-held-out R2 per PC of ridge models on family features F (dict name -> (n x w)): each family alone, all together, all but one."""
    names = list(F); models = {f"only:{m}": [m] for m in names} | {"all": names} | {f"drop:{m}": [x for x in names if x != m] for m in names}
    oof = {m: np.full(Vv.shape, np.nan) for m in models}; step, tot = 0, 5 * len(models)
    for f in range(5):
        Zb = {m: _reduce(F[m], fold, f, cap, n_fit) for m in names}
        for name, mem in models.items():
            te, o, _ = S.ridge_fold(np.hstack([Zb[m] for m in mem]), Vv, fold, f); oof[name][te] = o; step += 1; print(f"family ridge step {step}/{tot}", flush=True)
    rows = []
    for name in models:
        for j in range(Vv.shape[1]):
            r = K.r2_ci_chrom(bb, Vv[:, j], oof[name][:, j], chrom); rows.append(dict(model=name, pc=j + 1, r2=r[0], ci_lo=r[1], ci_hi=r[2]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ sample side
def sample_scores(blocks, train, mean, V):
    """Scores (patients x k) on the training axes V from an iterator of (h5 rows, beta block): (beta - train mean, missing = 0) @ V."""
    out = np.zeros((len(train), V.shape[1]))
    for r, x in blocks:
        x = x - mean; np.nan_to_num(x, copy=False, nan=0.0); out[np.searchsorted(train, r)] = x @ V
    return out


def type_table(Sc, types, rng, B=1000, min_n=20):
    """(per type and PC: n, mean score, CI over patients, mean/SD of all scores; eta2 of tumour type per PC). 'NA' (TARGET/unlabelled) is excluded."""
    ok = types != "NA"; Sc, types = Sc[ok], types[ok]; sd = Sc.std(0); m_all = Sc.mean(0); rows = []; ss_b = np.zeros(Sc.shape[1])
    for t in sorted(set(types)):
        x = Sc[types == t]; m = x.mean(0); ss_b += len(x) * (m - m_all) ** 2
        if len(x) < min_n:
            continue
        bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        for j in range(Sc.shape[1]):
            rows.append(dict(pc=j + 1, tumour_type=t, n=len(x), mean_score=m[j], ci_lo=np.percentile(bs[:, j], CI[0]), ci_hi=np.percentile(bs[:, j], CI[1]), z=m[j] / sd[j]))
    return pd.DataFrame(rows), ss_b / ((Sc - m_all) ** 2).sum(0)


# ------------------------------------------------------------------ self-check with a planted signal
def selfcheck():
    """Planted: track 7 defines axis 1 (+), track 11 axis 3 (-), axis 2 is noise; family A (with track 7) must explain axis 1, family B (noise tracks) nothing; planted tumour type X must be
    the top of axis 1; scores from blocks must equal the matrix product. The association must also reproduce the exact AUROC of r26's auroc_cols."""
    S.selfcheck(); rng = np.random.default_rng(0); n, T = 30000, 60
    chrom = rng.choice(sorted(S.M.CHROMS), n); fold = S.M.folds_for(chrom); bb = S.boot()
    p = rng.uniform(0.05, 0.3, T); p[[7, 11]] = 0.4; Y = (rng.random((n, T)) < p).astype(np.uint8)
    V = rng.normal(size=(n, 3)); V[:, 0] += Y[:, 7]; V[:, 2] -= 0.7 * Y[:, 11]
    d, auc, rd, ra = assoc(V, sparse.csr_matrix(Y), chrom, bb)
    assert all(np.allclose(auc[:, j], R26.auroc_cols(Y, np.repeat(V[:, [j]], T, 1))) for j in range(3)), "AUROC deviates from the exact one"
    assert np.argmax(np.abs(d[:, 0])) == 7 and np.argmax(np.abs(d[:, 2])) == 11 and d[11, 2] < 0 and auc[7, 0] > 0.6 and auc[11, 2] < 0.45, "planted tracks not recovered"
    lo, hi = np.percentile(rd, CI[0], axis=0), np.percentile(rd, CI[1], axis=0)
    assert lo[7, 0] > 0 and hi[11, 2] < 0 and ((lo[:, 1] > 0) | (hi[:, 1] < 0)).mean() < 0.15, "CIs: planted effect must exclude 0, noise axis must not"
    rho, rrho = spearman(V, np.c_[V[:, 0] * 2 + rng.normal(size=n), rng.normal(size=n)], chrom, bb)
    assert rho[0, 0] > 0.4 and abs(rho[0, 1]) < 0.05 and abs(rho[1, 0]) < 0.05 and np.percentile(rrho[:, 0, 0], 2.5) > 0.3, "spearman"
    F = {"A": Y[:, [7, 0, 1]], "B": Y[:, 20:40], "C": Y[:, [11, 2]]}; fr = family_r2(F, V.astype(np.float64), fold, chrom, bb, cap=8).set_index(["model", "pc"]).r2
    assert fr["only:A", 1] > 0.1 and fr["only:B", 1] < 0.02 and fr["only:C", 3] > 0.05 and fr["all", 1] - fr["drop:A", 1] > 0.1 and abs(fr["all", 2]) < 0.02, "family ridge"
    Bm = rng.normal(size=(200, 500)).astype(np.float32); Bm[::7, 3] = np.nan; mean = np.nanmean(Bm, 0); Vu = rng.normal(size=(500, 3)); tr = np.arange(0, 400, 2)
    Bc = np.nan_to_num(Bm - mean)
    got = sample_scores(iter([(tr[:100], Bm[:100].copy()), (tr[100:], Bm[100:].copy())]), tr, mean, Vu)
    assert np.allclose(got, Bc @ Vu, atol=1e-3), "sample_scores"
    ty = np.array(["X"] * 60 + ["Y"] * 60 + ["Z"] * 60 + ["NA"] * 20); Sc = rng.normal(size=(200, 2)); Sc[:60, 0] += 3
    tt, eta = type_table(Sc, ty, rng); top = tt[tt.pc == 1].sort_values("mean_score").tumour_type.iloc[-1]
    assert top == "X" and eta[0] > 0.3 > eta[1] and "NA" not in set(tt.tumour_type), "type table"
    print("selfcheck r35 ok", flush=True)


# ------------------------------------------------------------------ main
def fmt(name, e, lo, hi):
    return f"{name} {e:+.2f} [{lo:+.2f},{hi:+.2f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-pos", type=int, default=200); ap.add_argument("--cap", type=int, default=64); ap.add_argument("--min-tracks", type=int, default=8)
    a = ap.parse_args(); t0 = time.time(); k = a.k
    if a.smoke:
        a.min_pos, a.cap, a.min_tracks = 100, 16, 3
    selfcheck(); od = S.outdir("r35", a.smoke); bb = S.boot(); rng = np.random.default_rng(35)
    U = S.universe(a.smoke); ids, valid, fold = U.cpg_idx.to_numpy(), U.valid.to_numpy(), U.fold.to_numpy(); chrom = U.chrom.to_numpy()[valid]
    z = np.load(S.OUT / "r19/loadings.npz"); full = pd.read_parquet(S.ROOT / "outputs/encode_atlas_v1/loci.parquet", columns=["cpg_idx"]).cpg_idx.sort_values().to_numpy()
    assert len(z["V"]) == len(full), "loadings are not in the sorted-universe order"
    V = z["V"][np.searchsorted(full, ids)][:, :k]; shares = z["shares"][:k]; Vv = V[valid].astype(np.float64); fv = fold[valid]
    # ---- annotations
    cov = pd.read_parquet(S.ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx").reindex(ids)
    pmd = pd.read_parquet(S.ROOT / "data/derived/bioval_v2/pmd_decato2020/cpg_pmd_summary_universe.parquet").set_index("cpg_idx").reindex(ids)
    cont = pd.DataFrame({"mean_beta_train": U["mean"].to_numpy(), "sd_beta_train": U["sd"].to_numpy(), "replication_timing_z": U.rt.to_numpy(), "pmd_fraction": pmd.pmd_frac_all_samples.to_numpy(),
                         "cpg_density_hg38": cov.cpg_density_hg38.to_numpy(), "gc_content": cov.gc_content.to_numpy(), "log10_tss_dist": cov.tss_dist.to_numpy()})[valid].reset_index(drop=True)
    print("annotation NaN fraction:", cont.isna().mean().round(4).to_dict(), flush=True); assert cont.isna().mean().max() < 0.05
    cont = cont.fillna(cont.median())  # shortcut: <5% missing annotations filled with the median
    binary = pd.DataFrame({"CGI_island": cov.context == "island", "CGI_shore": cov.context == "shore", "CGI_shelf": cov.context == "shelf", "CGI_open_sea": cov.context == "open_sea",
                           "PMD_constitutive(>0.6)": pmd.pmd_frac_all_samples > 0.6, "probe_type_I": cov.probe_type == "I"})[valid].reset_index(drop=True)
    # ---- ENCODE tracks (R26 store and filter) + annotations as extra binary columns
    Yfull, meta = R26.tracks(U, a.min_pos); Yv = sparse.csr_matrix(Yfull[valid], dtype=np.float32); del Yfull
    inv = pd.read_csv(S.ROOT / "outputs/encode_atlas_v1/feature_inventory.csv").set_index("feature_column")
    meta = meta.assign(biosample_class=inv.reindex(meta.feature_column).encode_biosample_class.to_numpy())
    meta["target"] = np.where(meta.track_family == "dnase", "DNase", meta.encode_target.astype(str))
    meta["family"] = np.where(meta.track_family == "dnase", "DNase", np.where(meta.track_family == "histone", np.where(meta.target.isin(HIST_FAM), meta.target, "other_histone"),
                                                                     np.where(meta.target == "CTCF", "CTCF", "other_TF")))
    nT = Yv.shape[1]; print(f"{valid.sum()} valid CpGs, {nT} tracks:", meta.family.value_counts().to_dict(), f"({time.time() - t0:.0f}s)", flush=True)
    d, auc, rd, ra = assoc(Vv, sparse.hstack([Yv, sparse.csr_matrix(binary.to_numpy(np.float32))]), chrom, bb); print(f"association done ({time.time() - t0:.0f}s)", flush=True)
    rho, rrho = spearman(Vv, cont.to_numpy(), chrom, bb)
    # ---- long tables
    nA = nT + binary.shape[1]; q = lambda x, p: np.nanpercentile(x, p, axis=0).T.ravel()  # noqa: E731  (pc-major, then track)
    mt = pd.concat([meta[["feature_column", "encode_assay", "encode_target", "encode_biosample", "biosample_class", "family"]],
                    pd.DataFrame({"feature_column": -1, "encode_assay": "annotation", "encode_target": binary.columns, "encode_biosample": "", "biosample_class": "", "family": "annotation"})], ignore_index=True)
    TL = pd.concat([pd.DataFrame({"pc": np.repeat(np.arange(1, k + 1), nA), "d": d.T.ravel(), "d_lo": q(rd, CI[0]), "d_hi": q(rd, CI[1]), "auroc": auc.T.ravel(), "auroc_lo": q(ra, CI[0]), "auroc_hi": q(ra, CI[1])}),
                    pd.concat([mt] * k, ignore_index=True)], axis=1)
    TL["n_pos"] = np.tile(np.r_[np.asarray(Yv.sum(0)).ravel(), binary.sum().to_numpy()], k)
    TL.to_csv(od / "track_level.csv", index=False)
    # ---- by target and by biosample (raw and mark-adjusted)
    tg = meta.groupby("target").size(); targets = tg[tg >= 3].index.tolist(); tidx = {t: np.flatnonzero(meta.target.to_numpy() == t) for t in targets}
    BT, tm_pt, tm_rep = [], {}, {}
    for t in targets:
        for nm, pt, rp in (("d", d[:nT], rd[:, :nT]), ("auroc", auc[:nT], ra[:, :nT])):
            e, lo, hi = agg(pt, rp, tidx[t]); tm_pt[nm, t] = e; tm_rep[nm, t] = np.nanmean(rp[:, tidx[t]], 1)
        for j in range(k):
            BT.append(dict(pc=j + 1, target=t, n_tracks=len(tidx[t]), **{f"{m}{s}": v[j] for m, v in zip(("d", "auroc"), (agg(d[:nT], rd[:, :nT], tidx[t]), agg(auc[:nT], ra[:, :nT], tidx[t]))) for s, v in zip(("", "_lo", "_hi"), v)}))
    BT = pd.DataFrame(BT); BT.to_csv(od / "by_target.csv", index=False)
    tpos = {t: i for i, t in enumerate(targets)}; ti = meta.target.map(tpos).to_numpy()  # tracks of rare targets (< 3 tracks) have no mark mean: left out of the adjusted biosample means
    adj_pt = np.where(np.isnan(ti)[:, None], np.nan, d[:nT] - np.stack([tm_pt["d", t] for t in targets])[np.nan_to_num(ti).astype(int)])
    adj_rep = np.where(np.isnan(ti)[None, :, None], np.nan, rd[:, :nT] - np.stack([tm_rep["d", t] for t in targets], 1)[:, np.nan_to_num(ti).astype(int)])
    BS = []
    for col, key in (("encode_biosample", "biosample"), ("biosample_class", "biosample_class")):
        for g, idx in meta.groupby(col).indices.items():
            if len(idx) < (a.min_tracks if key == "biosample" else 1) or not g:
                continue
            raw, adj = agg(d[:nT], rd[:, :nT], idx), agg(adj_pt, adj_rep, idx)
            for j in range(k):
                BS.append(dict(pc=j + 1, level=key, name=g, n_tracks=len(idx), d=raw[0][j], d_lo=raw[1][j], d_hi=raw[2][j], d_markadj=adj[0][j], d_markadj_lo=adj[1][j], d_markadj_hi=adj[2][j]))
    BS = pd.DataFrame(BS); BS.to_csv(od / "by_biosample.csv", index=False)
    AN = pd.concat([pd.DataFrame([dict(pc=j + 1, annotation=c, stat="spearman_rho", effect=rho[i, j], lo=np.percentile(rrho[:, i, j], CI[0]), hi=np.percentile(rrho[:, i, j], CI[1]), auroc=np.nan)
                                  for i, c in enumerate(cont.columns) for j in range(k)]),
                    pd.DataFrame([dict(pc=j + 1, annotation=c, stat="d", effect=d[nT + i, j], lo=np.nanpercentile(rd[:, nT + i, j], CI[0]), hi=np.nanpercentile(rd[:, nT + i, j], CI[1]), auroc=auc[nT + i, j])
                                  for i, c in enumerate(binary.columns) for j in range(k)])]); AN.to_csv(od / "annotations.csv", index=False)
    # ---- families
    f_fam = od / "family_r2.csv"
    if f_fam.exists():
        FR = pd.read_csv(f_fam)
    else:
        F = {fam: Yv[:, np.flatnonzero(meta.family.to_numpy() == fam)].toarray() for fam in ["H3K27me3", "H3K36me3", "H3K9me3", "H3K4me3", "H3K4me1", "H3K27ac", "other_histone", "DNase", "CTCF", "other_TF"]}
        g = pd.concat([cont.drop(columns=["mean_beta_train", "sd_beta_train"]), binary.astype(float)], axis=1); F["genomic"] = ((g - g.mean()) / g.std()).to_numpy(np.float32)
        FR = family_r2(F, Vv, fv, chrom, bb, cap=a.cap); FR.to_csv(f_fam, index=False); del F
    print(f"families done ({time.time() - t0:.0f}s)", flush=True)
    # ---- sample side
    train, _ = K.patients(); types_all = K.tumour_types()
    if a.smoke:
        train = train[:600]
    f_sc = od / "scores_train.npz"
    if f_sc.exists():
        Sc = np.load(f_sc)["scores"]
    else:
        h5cpg = K.h5_cpg(); o = np.argsort(h5cpg); cols = o[np.searchsorted(h5cpg[o], ids)]; assert (h5cpg[cols] == ids).all()
        mean = U["mean"].to_numpy(np.float32); Sc = sample_scores(K.beta_rows(train, cols), train, mean, V.astype(np.float32)); np.savez(f_sc, scores=Sc, rows=train)
    print(f"scores {Sc.shape} ({time.time() - t0:.0f}s); mean/SD of the scores:", np.round(Sc.mean(0) / Sc.std(0), 3).tolist(), flush=True)
    if not a.smoke:  # the recomputed scores must be those of R19's SVD: same centring -> mean 0, variance ratios as the shares
        ss = (Sc ** 2).sum(0); assert np.all(np.abs(Sc.mean(0)) < 0.05 * Sc.std(0)), "scores are not centred: train mean beta differs from R19's"
        assert np.allclose(ss / ss[0], shares / shares[0], rtol=0.15), ("score variance ratios deviate from R19 shares", ss / ss[0], shares / shares[0])
    TT, eta2 = type_table(Sc, types_all[train], rng); TT.to_csv(od / "tumour_scores.csv", index=False)
    # ---- representation side
    RS = [pd.read_csv(p) for p in (S.ROOT / "outputs/paper_state_info_v1/r19/results.csv", S.ROOT / "outputs/paper_state_info_v1/r34/r19/results.csv") if p.exists()]
    RS = pd.concat(RS).drop_duplicates(["arm", "pc"]); RS.to_csv(od / "arm_r2.csv", index=False); R2 = RS.pivot(index="pc", columns="arm", values="r2")
    # ---- per-PC table
    stab = pd.read_csv(S.OUT / "r19/stability.csv").set_index("pc"); fr = FR.set_index(["model", "pc"]); fams = sorted(set(FR.model[FR.model.str.startswith("only:")].str[5:]))
    bt = BT.set_index(["target", "pc"]); an = AN.set_index(["annotation", "pc"]); rows = []
    for j in range(1, k + 1):
        tt = TT[TT.pc == j].sort_values("mean_score"); b = BT[(BT.pc == j) & (BT.n_tracks >= a.min_tracks)].sort_values("d"); bs = BS[(BS.pc == j) & (BS.level == "biosample")].sort_values("d_markadj")
        r = dict(pc=j, var_share=shares[j - 1], loading_corr_train_test=stab.loading_corr_train_test[j] if j in stab.index else np.nan, eta2_tumour_type=eta2[j - 1],
                 top_pos_types="; ".join(f"{t.tumour_type.replace('TCGA-', '')} {t.z:+.1f}SD (n={t.n})" for t in tt.iloc[::-1].head(3).itertuples()),
                 top_neg_types="; ".join(f"{t.tumour_type.replace('TCGA-', '')} {t.z:+.1f}SD (n={t.n})" for t in tt.head(3).itertuples()),
                 top_pos_marks="; ".join(fmt(t.target, t.d, t.d_lo, t.d_hi) for t in b.iloc[::-1].head(4).itertuples()), top_neg_marks="; ".join(fmt(t.target, t.d, t.d_lo, t.d_hi) for t in b.head(4).itertuples()),
                 top_pos_biosamples="; ".join(fmt(t.name, t.d_markadj, t.d_markadj_lo, t.d_markadj_hi) for t in bs.iloc[::-1].head(3).itertuples()),
                 top_neg_biosamples="; ".join(fmt(t.name, t.d_markadj, t.d_markadj_lo, t.d_markadj_hi) for t in bs.head(3).itertuples()))
        for c in CANON:
            if (c, j) in bt.index:
                r |= {f"d_{c}": bt.d[c, j], f"d_{c}_lo": bt.d_lo[c, j], f"d_{c}_hi": bt.d_hi[c, j], f"auroc_{c}": bt.auroc[c, j]}
        for c in an.index.levels[0]:
            r |= {f"{an.stat[c, j]}_{c}": an.effect[c, j], f"{c}_lo": an.lo[c, j], f"{c}_hi": an.hi[c, j]}
        r |= {"r2_marks_genomic_all": fr.r2["all", j], "r2_marks_genomic_all_lo": fr.ci_lo["all", j], "r2_marks_genomic_all_hi": fr.ci_hi["all", j]}
        r |= {f"r2_only_{m}": fr.r2[f"only:{m}", j] for m in fams} | {f"unique_r2_{m}": fr.r2["all", j] - fr.r2[f"drop:{m}", j] for m in fams}
        r |= {f"r2_arm_{m}": R2.loc[j, m] for m in R2.columns}
        for g, ms in ARM_GROUPS.items():
            ms = [m for m in ms if m in R2.columns]
            if ms:
                r[f"r2_group_{g}"] = R2.loc[j, ms].mean()
        fl = []
        if r["r2_marks_genomic_all"] < 0.2:
            fl.append("weak link to measured chromatin/genomic features (joint R2 < 0.2)")
        if max(abs(r.get(f"d_{c}", 0)) for c in CANON[:7]) < 0.3:
            fl.append("no mark with |d| >= 0.3")
        if eta2[j - 1] < 0.3:
            fl.append("not mainly tumour-type driven (eta2 < 0.3)")
        if r["loading_corr_train_test"] < 0.97:
            fl.append("loading less stable in test patients (r < 0.97)")
        if (j > 1 and shares[j - 1] / shares[j - 2] > 0.9) or (j < k and shares[j] / shares[j - 1] > 0.9):
            fl.append("eigenvalue within 10% of a neighbour: may mix with it (randomised SVD)")
        r["flags"] = " | ".join(fl); rows.append(r)
    PT = pd.DataFrame(rows); PT.to_csv(od / "per_pc_table.csv", index=False)
    # ---- summary.md
    lab = yaml.safe_load(open(od / "labels.yaml")) if (od / "labels.yaml").exists() else {}; L = ["# R35 atlas of co-variation axes", "",
        "Axes = top-10 sample PCs of the TCGA training patients (R19; PC sign is arbitrary). Everything is descriptive: associations of the CpG loading with measured chromatin / annotations, never causal. "
        "Labels are hypotheses; flags mark axes whose evidence is weak or ambiguous. d = standardised mean loading difference inside vs outside peaks (95% CI, chromosome block bootstrap, 22 blocks).", ""]
    for r in PT.itertuples():
        L += [f"## PC{r.pc}: {lab.get(r.pc, '(label not set)')}", f"- variance share {r.var_share:.1%}; tumour type explains {r.eta2_tumour_type:.0%} of the score variance; train-test loading r {r.loading_corr_train_test:.3f}",
              f"- tumour types, positive end: {r.top_pos_types}", f"- tumour types, negative end: {r.top_neg_types}", f"- marks (targets with >= {a.min_tracks} tracks), positive: {r.top_pos_marks}",
              f"- marks, negative: {r.top_neg_marks}", f"- biosamples (mark-adjusted d), positive: {r.top_pos_biosamples}; negative: {r.top_neg_biosamples}"]
        ann = AN[AN.pc == r.pc].set_index("annotation"); L.append("- annotations: " + "; ".join(fmt(c, ann.effect[c], ann.lo[c], ann.hi[c]) for c in ann.index))
        L.append(f"- variance of the loading explained (held-out R2): marks+genomic jointly {r.r2_marks_genomic_all:.2f}; alone: " + ", ".join(f"{m} {PT.loc[r.Index, f'r2_only_{m}']:.2f}" for m in fams))
        uq = sorted(((PT.loc[r.Index, f"unique_r2_{m}"], m) for m in fams), reverse=True)[:3]; L.append("- largest unique R2 (drop-one): " + ", ".join(f"{m} {v:.3f}" for v, m in uq))
        L.append("- canonical marks (d): " + "; ".join(fmt(c, PT.loc[r.Index, f"d_{c}"], PT.loc[r.Index, f"d_{c}_lo"], PT.loc[r.Index, f"d_{c}_hi"]) for c in CANON if f"d_{c}" in PT))
        L.append("- R2 of the representations: " + ", ".join(f"{g} {PT.loc[r.Index, f'r2_group_{g}']:.2f}" for g in ARM_GROUPS if f"r2_group_{g}" in PT))
        L += [f"- flags: {r.flags or 'none'}", ""]
    L += ["## Table", "", "```", PT[["pc", "var_share", "eta2_tumour_type", "r2_marks_genomic_all"] + [c for c in PT if c.startswith("r2_group_")]].round(3).to_string(index=False), "```", "",
          "Caveats: the loading is the covariance eigenvector (high-variance CpGs weigh most); randomised SVD (PCs 7-10 can mix); beta imputed by the train mean; no purity/age/sex adjustment; ENCODE biosamples are "
          "unevenly spread over marks (K562, HepG2...), so biosample means are given mark-adjusted; peak overlap of tracks is correlated across marks (marks are not independent explanations); chromatin R2 uses PCA-reduced "
          f"families (cap {a.cap}); bootstrap AUROC/rho use global ranks; tumour-type labels are TCGA projects (TARGET excluded).", ""]
    (od / "summary.md").write_text("\n".join(L)); print("\n".join(L)); print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
