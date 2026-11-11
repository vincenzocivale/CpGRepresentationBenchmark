#!/usr/bin/env python3
"""R33 embedding geometry: do the gLM / CpGPT branches lose to S2F embeddings because of anisotropy rather than missing information?

(1) Geometry of the raw frozen embeddings (and of k<=4 composition as reference), on a fixed random subsample of --n-geom CpGs (seed 17): share of variance
    on the top PC, effective rank (exp of the spectral entropy), participation ratio, PCs for 90% of the variance, mean pairwise cosine (exact, on raw vectors).
(2) Linear CKA (biased, feature-space form) between all arms on the same subsample.
(3) R25 probes re-run (same chromosome folds, ridge with inner-CV alpha, mean beta / SD / replication timing; same cached 512-PC projections for arms wider than
    --pca-dim, the covariance eigenbasis for narrower arms and composition) under corrections of the feature matrix. Every probe of R25 standardises features:
      std            R25 pipeline (reference): PCs (or raw features when narrow), each standardised
      centered       same features, centred, NOT rescaled: the ridge sees the raw anisotropy 
      whitened       PC scores standardised (decorrelated, unit variance); equal to `std` by construction for arms projected on PCs, so aliased there
      std_drop{k}    top-k PCs removed (k = 1, 3, 10), then standardised
      centered_drop{k}  top-k PCs removed, not rescaled
    Output: R2 per arm x target x correction (chromosome-bootstrap CI), arm ranking per correction, Spearman of each ranking with the `std` ranking and
    the family separation (lowest S2F R2 minus highest non-S2F, non-ENCODE R2): if it stays > 0 under every correction, anisotropy does not explain the gap.
Outputs outputs/paper_state_info_v1/r33/{geometry,cka,probes,ranking}.csv + summary.md.  python scripts/hal/r33_embedding_geometry.py [--smoke] [--arms a b]
  [--skip-geometry] [--skip-probes] [--n-geom 20000]
"""
import argparse
import time
import types

import numpy as np
import pandas as pd
import torch

import state_info_cohort as K
import state_info_common as S

TARGETS = ("mean_beta", "sd_beta", "rt")
KS = (1, 3, 10)
# shortcut: ridge_specs re-implements S.ridge_fold on shared Gram blocks using private chrom_probes helpers (_Suff, _ridge_paths); selfcheck asserts equality with S.ridge_fold
# shortcut: CKA is the biased estimator on 20k CpGs and the spectrum comes from a float32 Gram matrix; fine for ranks of a spectrum, not for tail eigenvalues < 1e-6 of the top


# ------------------------------------------------------------------ geometry and CKA
def spectrum(Xc):
    """Eigenvalues (desc) of the covariance of centred X and ||X^T X||_F (the Gram of the smaller side has the same Frobenius norm)."""
    n, D = Xc.shape
    t = torch.from_numpy(Xc); G = t.T @ t if D <= n else t @ t.T
    fro = float(torch.linalg.norm(G.double()))
    lam = torch.linalg.eigvalsh(G.double()).flip(0).clamp(min=0).numpy() / (n - 1)
    return lam, fro


def geometry_row(X, lam):
    n = len(X); u = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12); s = u.sum(0, dtype=np.float64)
    p = lam / lam.sum(); p = p[p > 0]
    return dict(D=X.shape[1], n=n, top_pc_share=lam[0] / lam.sum(), eff_rank=float(np.exp(-(p * np.log(p)).sum())), participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()),
                pcs_for_90pct=int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1), mean_cosine=float((s @ s - n) / (n * (n - 1))))


def cka(Xc, Yc, fx, fy):
    """Linear CKA of centred feature matrices: ||X^T Y||_F^2 / (||X^T X||_F ||Y^T Y||_F)."""
    M = torch.from_numpy(Xc).T @ torch.from_numpy(Yc)
    return float(torch.linalg.norm(M.double()) ** 2 / (fx * fy))


# ------------------------------------------------------------------ probes under corrections
def ridge_specs(F, Y, fold, f, specs, alphas=S.cp.RIDGE_ALPHAS):
    """Several ridge probes of outer fold f from ONE pass over F: specs = {name: (first_col, scaled)} = columns first_col.. of F, standardised (scaled) or only centred.
    Same protocol as S.ridge_fold (scaler on outer-train rows, inner leave-one-train-fold-out alpha, ties -> larger alpha, exact Gram); the Gram of each train fold is
    computed once and sub-blocked / rescaled per spec (9 probes cost about one). Returns {name: (test rows, OOF)}."""
    Y = np.asarray(Y, np.float64).reshape(len(F), -1); te = np.flatnonzero(fold == f); folds = [g for g in np.unique(fold) if g != f]
    rows = {g: np.flatnonzero(fold == g) for g in folds}; X = {g: F[rows[g]].astype(np.float64) for g in folds}
    suff = {g: S.cp._Suff(X[g], Y[rows[g]]) for g in folds}; tot = suff[folds[0]]
    for g in folds[1:]:
        tot = tot + suff[g]
    mu = tot.sx / tot.n; sd = np.sqrt(np.maximum(np.diag(tot.xtx) / tot.n - mu * mu, 0)); sd[sd == 0] = 1.0
    sub = lambda s, k, d: types.SimpleNamespace(n=s.n, sx=d * s.sx[k:], sy=s.sy, xtx=d[:, None] * s.xtx[k:, k:] * d[None], xty=d[:, None] * s.xty[k:])  # noqa: E731
    out = {}
    for name, (k, scaled) in specs.items():
        d = 1 / sd[k:] if scaled else np.ones(F.shape[1] - k); sse = np.zeros((len(alphas), Y.shape[1]))
        for g in folds:
            s = None
            for h in folds:
                if h != g:
                    s = sub(suff[h], k, d) if s is None else S.cp._Suff.__add__(s, sub(suff[h], k, d))
            mx, my, Ws = S.cp._ridge_paths(s, alphas)
            for ai, W in enumerate(Ws):
                sse[ai] += ((Y[rows[g]] - ((X[g][:, k:] * d - mx) @ W + my)) ** 2).sum(0)
        best = np.array([max(al for al, v in zip(alphas, sse[:, t]) if v == sse[:, t].min()) for t in range(Y.shape[1])])
        s = None
        for g in folds:
            s = sub(suff[g], k, d) if s is None else S.cp._Suff.__add__(s, sub(suff[g], k, d))
        mx, my, Ws = S.cp._ridge_paths(s, alphas); xte = F[te][:, k:].astype(np.float64) * d
        out[name] = (te, np.stack([(xte - mx) @ Ws[alphas.index(best[t])][:, t] + my[t] for t in range(Y.shape[1])], 1))
    return out


def eig_basis(Xfit):
    """(mean, V) with the columns of V the covariance eigenvectors of Xfit, largest variance first."""
    m = Xfit.mean(0, dtype=np.float64); w, V = np.linalg.eigh(np.cov(Xfit.astype(np.float64), rowvar=False))
    return m.astype(np.float32), V[:, ::-1].astype(np.float32)


def fold_oof(ref, P, aliased, Y, fold, f, oof):
    """Probes of all conditions for outer fold f into oof[name] (rows of the valid-CpG matrix)."""
    base = {"std": (0, True), "centered": (0, False)}
    drops = {f"{'std' if sc else 'centered'}_drop{k}": (k, sc) for k in KS for sc in (True, False)}
    sets = [(P, base | drops)] if aliased else [(P, {"whitened": (0, True)} | drops), (ref, base)]
    for F, sp in sets:
        for name, (te, o) in ridge_specs(F, Y, fold, f, sp).items():
            oof.setdefault(name, np.full(Y.shape, np.nan))[te] = o


def scores_for_fold(arm, store, X, U, f, a, od):
    """(ref features, PC scores, aliased) for outer fold f; PCs are fitted on training chromosomes only."""
    if store is not None and store.dim > a.pca_dim:
        P = S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, od)); return P, P, True
    rows = np.sort(np.random.default_rng(1000 + f).choice(np.flatnonzero(U.fold.to_numpy() != f), a.n_fit, replace=False)) if len(U) > a.n_fit else np.flatnonzero(U.fold.to_numpy() != f)
    m, V = eig_basis(X[rows])
    return X, ((X - m) @ V).astype(np.float32), False


def run_arm(arm, store, X, U, a, od, bb):
    valid, fold = U.valid.to_numpy(), U.fold.to_numpy()[U.valid.to_numpy()]; Y = U[["mean", "sd", "rt"]].to_numpy(np.float64)[valid]
    chrom = U.chrom.to_numpy()[valid]; oof = {}; t0 = time.time()
    for f in range(5):
        ref, P, aliased = scores_for_fold(arm, store, X, U, f, a, od)
        v = P[valid][:, :12].var(0); assert v[:3].mean() > v[3:].mean(), f"{arm}: leading PCs do not carry the most variance"  # fit order, not exact on held-out rows
        fold_oof(ref[valid], P[valid], aliased, Y, fold, f, oof)
        print(arm, f"step {f + 1}/5", flush=True)
    if aliased:
        oof["whitened"] = oof["std"]
    rows = []
    for c, o in oof.items():
        for t, name in enumerate(TARGETS):
            r = K.r2_ci_chrom(bb, Y[:, t], o[:, t], chrom)
            rows.append(dict(arm=arm, target=name, condition=c, r2=r[0], ci_lo=r[1], ci_hi=r[2], aliased=bool(aliased and c == "whitened"), n=len(Y)))
    return pd.DataFrame(rows).assign(seconds=time.time() - t0)


# ------------------------------------------------------------------ ranking table
def ranking(R):
    """Per target x condition: rank of each arm, rank shift vs `std`, Spearman of the ranking with `std`, family separation."""
    out, sep = [], []
    for (t, c), d in R.groupby(["target", "condition"]):
        d = d.assign(rank=d.r2.rank(ascending=False).astype(int)); out.append(d.assign(family=d.arm.map(S.FAMILY)))
        s2f, oth = d[d.arm.map(S.FAMILY) == "S2F"].r2, d[d.arm.map(S.FAMILY).isin(["gLM", "methylation FM"])].r2
        sep.append(dict(target=t, condition=c, s2f_min_minus_nonS2F_max=(s2f.min() - oth.max()) if len(s2f) and len(oth) else np.nan))
    O = pd.concat(out); ref = O[O.condition == "std"].set_index(["target", "arm"])["rank"]
    O["rank_std"] = [ref.get((t, a), np.nan) for t, a in zip(O.target, O.arm)]; O["rank_shift"] = O["rank_std"] - O["rank"]
    rho = O.groupby(["target", "condition"]).apply(lambda d: d["rank"].corr(d["rank_std"], method="spearman"), include_groups=False).rename("spearman_vs_std").reset_index()
    return O, pd.DataFrame(sep).merge(rho, on=["target", "condition"])


# ------------------------------------------------------------------ self-check
def selfcheck():
    S.selfcheck(); rng = np.random.default_rng(0)
    iso = rng.normal(size=(4000, 20)).astype(np.float32); lam, _ = spectrum(iso - iso.mean(0)); g = geometry_row(iso, lam)
    assert g["eff_rank"] > 18 and g["top_pc_share"] < 0.15 and abs(g["mean_cosine"]) < 0.05, g
    an = rng.normal(size=(4000, 20)).astype(np.float32); an[:, 0] *= 10; an += 20; lam, _ = spectrum(an - an.mean(0)); g = geometry_row(an, lam)
    assert g["top_pc_share"] > 0.8 and g["mean_cosine"] > 0.9 and g["eff_rank"] < 3, g  # planted: one dominant direction + a common offset
    X = rng.normal(size=(2000, 15)).astype(np.float32); Q = np.linalg.qr(rng.normal(size=(15, 15)))[0].astype(np.float32); Z = rng.normal(size=(2000, 15)).astype(np.float32)
    c = lambda A: A - A.mean(0)  # noqa: E731
    f = {k: spectrum(c(v))[1] for k, v in dict(X=X, XQ=X @ Q, Z=Z).items()}
    assert abs(cka(c(X), c(X @ Q), f["X"], f["XQ"]) - 1) < 1e-4 and cka(c(X), c(Z), f["X"], f["Z"]) < 0.05, "CKA invariances"
    # probe corrections on a planted embedding: latent sd 100, 2, ..., 1 (index 5, the smallest), rotated; y1 = top latent, y2 = the smallest-variance latent; one tiny-variance latent for the scaler check
    n = 3000; L = rng.normal(size=(n, 12)); L[:, 0] *= 100; L[:, 1:] *= 2; L[:, 5] /= 2; Qr = np.linalg.qr(rng.normal(size=(12, 12)))[0]; Xe = (L @ Qr).astype(np.float32) + 7
    Y = np.c_[L[:, 0] / 100 + 0.3 * rng.normal(size=n), L[:, 5] + 0.3 * rng.normal(size=n)]; fold = rng.integers(0, 5, n)
    oof = {}; m, V = eig_basis(Xe); P = ((Xe - m) @ V).astype(np.float32)
    for f_ in range(5):
        fold_oof(Xe, P, False, Y, fold, f_, oof)
    r2 = lambda o, j: 1 - ((Y[:, j] - o[:, j]) ** 2).sum() / ((Y[:, j] - Y[:, j].mean()) ** 2).sum()  # noqa: E731
    assert r2(oof["std"], 0) > 0.85 and r2(oof["std"], 1) > 0.85 and r2(oof["whitened"], 1) > 0.85, "reference probes"
    assert r2(oof["std_drop1"], 0) < 0.2 and r2(oof["std_drop1"], 1) > 0.85, "removing the top PC must kill the target tied to it and keep the other"
    assert r2(oof["centered_drop1"], 0) < 0.2 and r2(oof["centered_drop10"], 1) > 0.85 and r2(oof["std_drop10"], 0) < 0.2
    ref = S.ridge_fold(Xe, Y, fold, 0)[1]; mine = ridge_specs(Xe, Y, fold, 0, {"std": (0, True)})["std"][1]
    assert np.allclose(ref, mine, atol=1e-6), "ridge_specs deviates from S.ridge_fold (R25 protocol)"
    x0 = (1e-3 * rng.normal(size=(n, 1))).astype(np.float32); y0 = 1e3 * x0 + 0.3 * rng.normal(size=(n, 1))  # tiny-variance feature: unscaled ridge shrinks it, standardised does not
    r0 = ridge_specs(x0, y0, fold, 0, {"s": (0, True), "u": (0, False)}); ss, su = r0["s"][1][:, 0], r0["u"][1][:, 0]; te = fold == 0
    q = lambda p: 1 - ((y0[te, 0] - p) ** 2).sum() / ((y0[te, 0] - y0[te, 0].mean()) ** 2).sum()  # noqa: E731
    assert q(ss) > 0.8 and q(su) < q(ss) - 0.3, ("unscaled probe must be hurt by a tiny-variance feature", q(ss), q(su))
    y = rng.normal(size=5000); p = y + rng.normal(size=5000); ch = rng.choice(sorted(S.M.CHROMS), 5000); bb = S.boot()
    a, b = S.r2_ci(bb, y, p, ch), K.r2_ci_chrom(bb, y, p, ch)
    assert np.allclose(a[:3], b[:3]) and np.allclose(a[3], b[3]), "fast chromosome bootstrap deviates from S.r2_ci"
    print("selfcheck r33 ok", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*")
    ap.add_argument("--skip-geometry", action="store_true"); ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000); ap.add_argument("--n-geom", type=int, default=20000)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.n_geom = 32, 3000, 3000
        a.arms = a.arms or ["cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "regulatory_histone_dnase_v1"]
    selfcheck(); od, od25 = S.outdir("r33", a.smoke), S.outdir("r25", a.smoke); U = S.universe(a.smoke); ids = U.cpg_idx.to_numpy()
    C = S.composition(U, 3 if a.smoke else 4, od25); S.comp_selfcheck(C, 3 if a.smoke else 4); arms = a.arms or list(S.ARMS) + list(S.ENCODE); t0 = time.time()
    if not a.skip_geometry:
        rows = np.sort(np.random.default_rng(17).choice(len(U), min(a.n_geom, len(U)), replace=False)); G, Xc, fro = [], {}, {}
        for k, arm in enumerate(["composition"] + arms):
            X = C[rows] if arm == "composition" else S.load_store(arm).load(ids[rows])
            Xc[arm] = (X - X.mean(0)).astype(np.float32); lam, fro[arm] = spectrum(Xc[arm])
            G.append(dict(arm=arm, family=S.FAMILY.get(arm, "composition"), **geometry_row(X, lam))); print(f"geometry step {k + 1}/{len(arms) + 1} {arm}", flush=True)
        pd.DataFrame(G).to_csv(od / "geometry.csv", index=False); K_ = []; names = list(Xc)
        for i, x in enumerate(names):
            for j, y in enumerate(names[i:], i):
                K_.append(dict(arm_a=x, arm_b=y, cka=cka(Xc[x], Xc[y], fro[x], fro[y]))); K_.append(dict(arm_a=y, arm_b=x, cka=K_[-1]["cka"]))
            print(f"cka step {i + 1}/{len(names)}", flush=True)
        pd.DataFrame(K_).drop_duplicates(["arm_a", "arm_b"]).to_csv(od / "cka.csv", index=False); del Xc
    if not a.skip_probes:
        bb = S.boot()
        for arm in [None] + arms:
            name = arm or "composition"; fcsv = od / f"arm_{name}.csv"
            if fcsv.exists():
                continue
            store = S.load_store(arm) if arm else None; X = C if arm is None else store.load(ids)
            run_arm(name, store, X, U, a, od25, bb).to_csv(fcsv, index=False); del X; print(name, "done", flush=True)
        R = pd.concat([pd.read_csv(od / f"arm_{n}.csv") for n in ["composition"] + arms]); R["family"] = R.arm.map(S.FAMILY).fillna("composition")
        R.to_csv(od / "probes.csv", index=False); O, sep = ranking(R); O.to_csv(od / "ranking.csv", index=False); sep.to_csv(od / "separation.csv", index=False)
        conds = ["std", "centered", "whitened"] + [f"std_drop{k}" for k in KS] + [f"centered_drop{k}" for k in KS]
        txt = "# R33 embedding geometry\n\nPooled chromosome-held-out R2 (CIs in probes.csv); `whitened` is aliased to `std` for arms projected on PCs.\n\n"
        for t in TARGETS:
            p = R[R.target == t].pivot(index="arm", columns="condition", values="r2")[[c for c in conds if c in set(R.condition)]]
            rk = O[O.target == t].pivot(index="arm", columns="condition", values="rank")[p.columns]
            txt += f"## {t}: R2\n\n```\n{p.round(3).to_string()}\n```\n\nrank\n\n```\n{rk.to_string()}\n```\n\n"
        txt += "Ranking agreement with `std` and family separation (lowest S2F R2 minus highest gLM / methylation-FM R2):\n\n```\n" + sep.round(3).to_string(index=False) + "\n```\n"
        if (od / "geometry.csv").exists():
            txt += "\nGeometry:\n\n```\n" + pd.read_csv(od / "geometry.csv").round(3).to_string(index=False) + "\n```\n"
        (od / "summary.md").write_text(txt); print(txt)
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
