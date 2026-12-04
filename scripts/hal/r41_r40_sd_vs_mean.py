#!/usr/bin/env python3
"""R41 (SD vs mean) and R40 (variability within tumour type): CPU ridge probes on the R25 pipeline (same CpGs, chromosome folds, PCA-512, inner-CV ridge, chromosome bootstrap).

Targets (train patients only): sd = R25 between-sample SD; sd_resid = pooled within-tumour-type SD (beta centred per GDC project, TCGA types with >= 10 training patients);
sd_tcga = ordinary SD over the same patients/observations (apples-to-apples denominator for the R40 ratio).
Per arm and target: baseline = gradient-boosted trees on measured mean mu and mu(1-mu) (out-of-fold by chromosome); embedding alone (= R25 probe);
resid = baseline + ridge on the embedding fitted to the baseline residual; mu+emb = ridge on [embedding, spline(mu), mu(1-mu)]; R2 inside 10 equal-count bins of mu.
Outputs outputs/paper_state_info_v1/{r41,r40}/ (arm_<arm>.csv, bins_<arm>.csv, results.csv). No test split is read.
  python scripts/hal/r41_r40_sd_vs_mean.py [--smoke] [--arms a b]
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import SplineTransformer

import state_info_cohort as K
import state_info_common as S

TARGETS = ("sd", "sd_resid", "sd_tcga")
ORDER = ["regulatory_raw2492", "regulatory_histone_dnase_v1", "deepcpg_dna_locus", "cpgpt_large_locus", "ntv3_pre_latent_native",
         "ntv3_post_latent_native", "caduceus_ph_locus", "alphagenome_locus", "enformer_latent_native", "sei_latent_native"]
NBIN = 10


def within_type_targets(U, od, smoke):
    """sd_resid, sd_tcga per universe CpG from the training patients' TCGA betas (type centring with the R18 training-patient type priors)."""
    f = od / f"targets_N{len(U)}.npz"
    if f.exists():
        z = np.load(f); return z["sd_resid"], z["sd_tcga"]
    train, _ = K.patients(); types = K.tumour_types(); cpg = K.h5_cpg()
    o = np.argsort(cpg); col = o[np.searchsorted(cpg[o], U.cpg_idx.to_numpy())]
    assert (cpg[col] == U.cpg_idx.to_numpy()).all()
    z = np.load(S.OUT / "r18" / "type_prior.npz"); names, prior, ntrain = z["names"], z["prior"][:, col].astype(np.float64), z["ntrain"]
    keep = np.flatnonzero(ntrain >= 10); names, prior, ntrain = names[keep], prior[keep], ntrain[keep]
    rows = train[np.isin(types[train], names)]
    if smoke:
        rows = rows[:600]  # shortcut: smoke = 600 patients, plumbing only
    ti = np.searchsorted(names, types)
    n_types = len(names); N = len(U)
    ss = np.zeros(N); s1 = np.zeros(N); s2 = np.zeros(N); cnt = np.zeros((n_types, N), np.int32)
    t0 = time.time()
    for r, x in K.beta_rows(rows, col):
        x = x.astype(np.float64)
        for k in np.unique(ti[r]):
            sub = x[ti[r] == k]; m = np.isfinite(sub) & np.isfinite(prior[k])
            ss += np.where(m, (sub - prior[k]) ** 2, 0).sum(0); s1 += np.where(m, sub, 0).sum(0); s2 += np.where(m, sub * sub, 0).sum(0); cnt[k] += m.sum(0)
        print(f"targets: rows up to {r[-1]} ({time.time() - t0:.0f}s)", flush=True)
    n = cnt.sum(0); kk = (cnt > 0).sum(0)
    with np.errstate(all="ignore"):
        sd_resid = np.where(n - kk >= 30, np.sqrt(ss / (n - kk)), np.nan); sd_tcga = np.where(n >= 31, np.sqrt(np.maximum(s2 - s1 * s1 / n, 0) / (n - 1)), np.nan)
    print(f"within-type targets: {len(rows)} patients, {n_types} types; finite resid {np.isfinite(sd_resid).sum()}/{N}; corr(sd_resid, R25 sd) "
          f"{np.corrcoef(sd_resid[np.isfinite(sd_resid)], U.sd.to_numpy()[np.isfinite(sd_resid)])[0, 1]:.3f}", flush=True)
    np.savez(f, sd_resid=sd_resid, sd_tcga=sd_tcga, n_obs=n, types=names)
    return sd_resid, sd_tcga


def baseline_folds(F, Y, ok, fold):
    """per fold f: (N, 3) predictions of GBT(mu, mu(1-mu)) trained on the training chromosomes' valid CpGs (OOF for fold f rows)."""
    out = {}
    for f in range(5):
        tr = ok & (fold != f); P = np.zeros((len(F), Y.shape[1]))
        for t in range(Y.shape[1]):
            P[:, t] = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=500, random_state=17).fit(F[tr], Y[tr, t]).predict(F)
        out[f] = P
    return out


def run_arm(arm, U, C, Y, ok, BF, Bm, a, cache):
    fold = U.fold.to_numpy(); fv = fold[ok]; Yv = Y[ok]
    store = X = None
    if arm:
        store = S.load_store(arm); X = store.load(U.cpg_idx.to_numpy())
    oof = {v: np.full(Yv.shape, np.nan) for v in ("baseline", "embedding", "resid", "mu+emb")}
    for f in range(5):
        tr = np.flatnonzero(fold != f); te_rows = np.flatnonzero(fv == f)
        if arm is None:
            Cf = S.comp_design(C, U, f, a.pca_dim, a.n_fit, cache); mu, sd = Cf[tr].mean(0), Cf[tr].std(0); sd[sd == 0] = 1; Z = ((Cf - mu) / sd).astype(np.float32)
        else:
            Z = S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, cache))
        Zv = Z[ok]; Bv = BF[f][ok]
        oof["baseline"][te_rows] = Bv[te_rows]
        te, o, _ = S.ridge_fold(Zv, Yv, fv, f); oof["embedding"][te] = o
        te, o, _ = S.ridge_fold(Zv, Yv - Bv, fv, f); oof["resid"][te] = Bv[te] + o
        te, o, _ = S.ridge_fold(np.c_[Zv, Bm[ok]], Yv, fv, f); oof["mu+emb"][te] = o
        print(arm, f"step {f + 1}/5", flush=True)
    return oof


def score(arm, U, ok, oof, Y, bb):
    chrom = U.chrom.to_numpy()[ok]; Yv = Y[ok]; mu = U["mean"].to_numpy()[ok]
    edges = np.quantile(mu, np.linspace(0, 1, NBIN + 1)); bi = np.minimum(np.searchsorted(edges, mu, side="right") - 1, NBIN - 1)
    rows, bins, rep = [], [], {}
    for v, o in oof.items():
        for t, name in enumerate(TARGETS):
            p, lo, hi, rep[t, v] = K.r2_ci_chrom(bb, Yv[:, t], o[:, t], chrom)
            rows.append(dict(arm=arm, target=name, variant=v, metric="r2", value=p, ci_lo=lo, ci_hi=hi, n=len(chrom)))
            for b in range(NBIN):
                m = bi == b; p, lo, hi, _ = K.r2_ci_chrom(bb, Yv[m, t], o[m, t], chrom[m])
                bins.append(dict(arm=arm, target=name, variant=v, bin=b, mu_lo=edges[b], mu_hi=edges[b + 1], n=int(m.sum()), value=p, ci_lo=lo, ci_hi=hi))
    for t, name in enumerate(TARGETS):  # increments over the baseline, paired by replicate
        for v in ("embedding", "resid", "mu+emb"):
            d = rep[t, v] - rep[t, "baseline"]; pt = [r["value"] for r in rows if r["target"] == name and r["variant"] == v and r["metric"] == "r2"][0] \
                - [r["value"] for r in rows if r["target"] == name and r["variant"] == "baseline" and r["metric"] == "r2"][0]
            rows.append(dict(arm=arm, target=name, variant=v, metric="r2_increment_over_baseline", value=pt, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), n=len(chrom)))
    pt = {(r["target"], r["variant"]): r["value"] for r in rows if r["metric"] == "r2"}
    for num, den in ((1, 0), (1, 2)):  # R40 ratios: residual-SD R2 over total-SD R2 (R25 SD; SD over the same TCGA patients)
        for v in ("embedding", "resid"):
            d = rep[num, v] / rep[den, v]
            rows.append(dict(arm=arm, target=f"ratio:{TARGETS[num]}/{TARGETS[den]}", variant=v, metric="ratio", value=pt[TARGETS[num], v] / pt[TARGETS[den], v],
                             ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), n=len(chrom)))
    return rows, bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*"); ap.add_argument("--pca-dim", type=int, default=512)
    ap.add_argument("--n-fit", type=int, default=60000); ap.add_argument("--kmax", type=int, default=4)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.kmax = 32, 3000, 3; a.arms = a.arms or ["deepcpg_dna_locus"]
    S.selfcheck()
    od41, od40 = S.outdir("r41", a.smoke), S.outdir("r40", a.smoke); U = S.universe(a.smoke)
    C = S.composition(U, a.kmax, S.outdir("r25", a.smoke)); S.comp_selfcheck(C, a.kmax)
    sd_resid, sd_tcga = within_type_targets(U, od40, a.smoke)
    Y = np.c_[U.sd.to_numpy(), sd_resid, sd_tcga]; ok = U.valid.to_numpy() & np.isfinite(Y).all(1)
    mu = U["mean"].to_numpy(); F = np.c_[mu, mu * (1 - mu)]
    mz = np.nan_to_num(mu)  # non-valid CpGs (mu NaN) are never used
    Bm = np.c_[SplineTransformer(n_knots=8, degree=3).fit(mz[ok, None]).transform(mz[:, None]), mz * (1 - mz)].astype(np.float32)
    print(f"universe {len(U)} CpGs, valid R25 {int(U.valid.sum())}, used {int(ok.sum())}", flush=True)
    BF = baseline_folds(F, Y, ok, U.fold.to_numpy()); bb = S.boot()
    arms = a.arms or [x for x in ORDER if x in S.ARMS or x in S.ENCODE]
    for arm in [None] + arms:
        name = arm or "composition"; f41 = od41 / f"arm_{name}.csv"
        if f41.exists():
            continue
        cache = (S.ROOT / ("outputs/paper_state_info_v1/r34/r25" + S.SUF)) if arm and arm.startswith("caduceus") and not a.smoke else S.outdir("r25", a.smoke)
        t0 = time.time(); oof = run_arm(arm, U, C, Y, ok, BF, Bm, a, cache)
        np.savez(od41 / f"oof_{name}.npz", cpg_idx=U.cpg_idx.to_numpy()[ok], **{k.replace("+", "_"): v.astype(np.float32) for k, v in oof.items()})
        rows, bins = score(name, U, ok, oof, Y, bb)
        R, Bn = pd.DataFrame(rows).assign(seconds=time.time() - t0), pd.DataFrame(bins)
        sel41 = R.target == "sd"; sel40 = ~sel41
        Bn[Bn.target == "sd"].to_csv(od41 / f"bins_{name}.csv", index=False); Bn[Bn.target != "sd"].to_csv(od40 / f"bins_{name}.csv", index=False)
        R[sel40].to_csv(od40 / f"arm_{name}.csv", index=False); R[sel41].to_csv(f41, index=False)  # r41 file last: its existence marks the arm done
        e = R[(R.target == "sd") & (R.variant == "embedding") & (R.metric == "r2")].value.iloc[0]
        ref = pd.read_csv(cache / "results.csv") if (cache / "results.csv").exists() and not a.smoke else None
        if ref is not None:  # self-check: the sd embedding probe must reproduce the R25 sd_beta R2 (same CpGs up to dropped NaN targets)
            r = ref[(ref.arm == name) & (ref.target == "sd_beta") & (ref.variant == ("embedding" if arm else "composition")) & (ref.metric == "r2")].value.iloc[0]
            print(f"SELFCHECK {name}: sd embedding R2 {e:.4f} vs R25 {r:.4f} diff {e - r:+.4f}", "OK" if abs(e - r) <= 0.005 else "MISMATCH", flush=True)
        print(name, "done in", round(time.time() - t0), "s; sd embedding R2", round(e, 4), flush=True)
    for od in (od41, od40):
        pd.concat([pd.read_csv(f) for f in sorted(od.glob("arm_*.csv"))]).to_csv(od / "results.csv", index=False)
        pd.concat([pd.read_csv(f) for f in sorted(od.glob("bins_*.csv"))]).to_csv(od / "bins.csv", index=False)


if __name__ == "__main__":
    main()
