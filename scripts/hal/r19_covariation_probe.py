#!/usr/bin/env python3
"""R19 co-methylation probe: does the frozen embedding of a CpG predict how that CpG covaries across patients (second moment), beyond its mean level (first moment)?

1. Sample PCA of the TRAINING patients' beta matrix (7,342 x 408,399, centred per CpG, missing values = training CpG mean): top --k = 10 PCs.
   Loading of CpG c on PC j = the unit-norm CpG-space eigenvector V[c, j] (randomised SVD, torch.svd_lowrank, seed 17).
2. Stability, from TEST patients: their scores on the training axes V_j, then the regression slope of every CpG on that score inside the test patients
   (the test-patient analogue of the loading, same units as V). stability.csv: Pearson r over CpGs between training loading and test loading per PC,
   and the share of the test patients' variance on the axis. Descriptive only (no selection uses the test patients; the freeze is untouched).
3. Probes (chromosome-held-out, frozen 5 folds, ridge with inner-CV alpha as R25, 512 cached PCs per fold for wide arms): per PC, R2 of the loading
   predicted from (a) each embedding, (b) k<=4 composition (ridge, as R25), (c) the R31 boosted trees on k<=5 composition (same fit_predict and hyper-parameters,
   <= --n-train rows per fit). R2 with chromosome-bootstrap CI (1,000 draws); corr2_test_loading = squared Pearson r of the OOF prediction with the TEST-patient loading.
Outputs outputs/paper_state_info_v1/r19/{loadings.npz (V, scores, shares), stability,results}.csv + summary.md.
  python scripts/hal/r19_covariation_probe.py [--smoke] [--arms a b] [--no-trees] [--k 10]
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import r31_nonlinear_sequence_baseline as R31
import state_info_cohort as K
import state_info_common as S

# shortcut: randomised SVD (q = k + 30, 6 power iterations) instead of an exact SVD; PCs with near-equal eigenvalues (usually PC 7-10) can mix, R2 per PC is then blurred, not biased
# shortcut: missing beta (about 2%) imputed by the CpG training mean before PCA; no covariate or purity adjustment: the PCs mostly track tumour type, which is the point (shared programme)
# shortcut: the loading is the covariance eigenvector, dominated by high-variance CpGs; no per-CpG standardisation (a correlation PCA would weight all CpGs equally)


def centre_in_place(B):
    """Subtract the per-CpG mean (NaN-aware, in column blocks) from B and set missing values to 0 (= the mean). Returns the mean."""
    mean = np.empty(B.shape[1], np.float32)
    for s in range(0, B.shape[1], 20000):
        blk = B[:, s:s + 20000]; mean[s:s + 20000] = np.nanmean(blk, 0); blk -= mean[s:s + 20000]; np.nan_to_num(blk, copy=False, nan=0.0)
    return mean


def sample_pca(Bc, k, seed=17):
    """Top-k PCs of the centred matrix Bc (patients x CpGs): (V (CpGs x k), scores (patients x k), share of total variance (k,))."""
    torch.manual_seed(seed); t = torch.from_numpy(Bc)
    U, Sv, V = torch.svd_lowrank(t, q=k + 30, niter=6)
    total = float((t.double() ** 2).sum()) if Bc.size < 5e8 else sum(float((t[i:i + 500].double() ** 2).sum()) for i in range(0, len(t), 500))
    return V[:, :k].numpy(), (U[:, :k] * Sv[:k]).numpy(), (Sv[:k].double() ** 2 / total).numpy()


def test_loadings(Bte, mean, V):
    """(slope of every CpG on the test-patient score along each training axis (CpGs x k), score share of the test variance per axis (k,)). Bte is modified."""
    Bte -= mean; np.nan_to_num(Bte, copy=False, nan=0.0)
    s = Bte @ V; s -= s.mean(0); Bte -= Bte.mean(0)
    return (Bte.T @ s) / (s ** 2).sum(0), (s ** 2).sum(0) / (Bte.astype(np.float64) ** 2).sum()


def probe_pcs(Z, V, fold, f, te_loadings=None):
    """Ridge OOF of all k loadings for outer fold f: (rows te, predictions (len(te), k))."""
    te, o, _ = S.ridge_fold(Z, V, fold, f)
    return te, o


def selfcheck():
    """Planted co-methylation: 3 patient-level factors whose CpG loadings are linear in a planted 8-d embedding, noise elsewhere. The probe must recover them
    (R2 > 0.7 on PC1-3), the stability check must show the same axes in new patients, and a shuffled embedding must predict nothing."""
    S.selfcheck(); rng = np.random.default_rng(0); nc, k = 6000, 6
    E_ = rng.normal(size=(nc, 8)); Lw = np.stack([E_ @ rng.normal(size=8) for _ in range(3)], 1); Lw /= np.linalg.norm(Lw, axis=0)  # CpG-space factor axes (orthogonalised below)
    Lw = np.linalg.qr(Lw)[0]
    def cohort(n):
        F = rng.normal(size=(n, 3)) * np.array([6.0, 4.0, 3.0]) * np.sqrt(nc) / 10  # distinct factor strengths -> distinct eigenvalues
        return (F @ Lw.T + 0.3 * rng.normal(size=(n, nc)) + 0.5).astype(np.float32)
    Btr, Bte = cohort(400), cohort(150); mean = centre_in_place(Btr); V, sc, sh = sample_pca(Btr, k)
    L, _ = test_loadings(Bte, mean, V); r = [np.corrcoef(V[:, j], L[:, j])[0, 1] for j in range(3)]
    assert min(abs(x) for x in r) > 0.9, ("training and test loadings must agree on planted axes", r)
    fold = rng.integers(0, 5, nc); oof, oofs = np.zeros((nc, k)), np.zeros((nc, k)); Es = E_[rng.permutation(nc)]
    for f in range(5):
        te, o = probe_pcs(E_, V, fold, f); oof[te] = o; te, o = probe_pcs(Es, V, fold, f); oofs[te] = o
    r2 = lambda p, j: 1 - ((V[:, j] - p[:, j]) ** 2).sum() / ((V[:, j] - V[:, j].mean()) ** 2).sum()  # noqa: E731
    assert min(r2(oof, j) for j in range(3)) > 0.7 and max(r2(oof, j) for j in range(3, k)) < 0.2 and max(r2(oofs, j) for j in range(k)) < 0.05, "probe recovery / null"
    bb = S.boot(); ch = rng.choice(sorted(S.M.CHROMS), nc); a, b = S.r2_ci(bb, V[:, 0], oof[:, 0], ch), K.r2_ci_chrom(bb, V[:, 0], oof[:, 0], ch)
    assert np.allclose(a[:3], b[:3]), "fast chromosome bootstrap deviates from S.r2_ci"
    print("selfcheck r19 ok", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*"); ap.add_argument("--no-trees", action="store_true")
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000)
    ap.add_argument("--n-train", type=int, default=100_000); ap.add_argument("--max-iter", type=int, default=300); ap.add_argument("--max-features", type=float, default=0.2)
    ap.add_argument("--kmax-lin", type=int, default=4); ap.add_argument("--kmax-tree", type=int, default=5)
    a = ap.parse_args(); n_tr_pat = n_te_pat = None
    if a.smoke:  # shortcut: smoke = 22,960 CpGs, 600 training / 150 test patients, 32 PCs, 3,000-row trees; timing and plumbing only
        a.pca_dim, a.n_fit, a.n_train, a.max_iter, a.kmax_lin, a.kmax_tree, n_tr_pat, n_te_pat = 32, 3000, 3000, 30, 3, 3, 600, 150
        a.arms = a.arms or ["cpgpt_large_locus", "deepcpg_dna_locus", "regulatory_histone_dnase_v1"]
    selfcheck(); od, od25, od31 = S.outdir("r19", a.smoke), S.outdir("r25", a.smoke), S.outdir("r31", a.smoke)
    t0 = time.time(); U = S.universe(a.smoke); ids = U.cpg_idx.to_numpy(); valid, fold = U.valid.to_numpy(), U.fold.to_numpy(); chrom = U.chrom.to_numpy()[valid]
    h5cpg = K.h5_cpg(); o = np.argsort(h5cpg); cols = o[np.searchsorted(h5cpg[o], ids)]; assert (h5cpg[cols] == ids).all()
    train, test = K.patients()
    if a.smoke:
        train, test = train[:n_tr_pat], test[:n_te_pat]
    f_load = od / "loadings.npz"
    if f_load.exists():
        z = np.load(f_load); V, shares = z["V"], z["shares"]; L = z["L"]; test_share = z["test_share"]
    else:
        Btr = np.concatenate([x for _, x in K.beta_rows(train, cols)]); print(f"train matrix {Btr.shape} read in {time.time() - t0:.0f}s", flush=True)
        mean = centre_in_place(Btr); t1 = time.time(); V, _, shares = sample_pca(Btr, a.k); del Btr; print(f"sample PCA in {time.time() - t1:.0f}s", flush=True)
        Bte = np.concatenate([x for _, x in K.beta_rows(test, cols)]); L, test_share = test_loadings(Bte, mean, V); del Bte
        np.savez(f_load, V=V, L=L, shares=shares, test_share=test_share)
    stab = pd.DataFrame([dict(pc=j + 1, train_var_share=shares[j], test_var_share_on_axis=test_share[j], loading_corr_train_test=np.corrcoef(V[valid, j], L[valid, j])[0, 1],
                              slope_test_on_train=np.polyfit(V[valid, j], L[valid, j], 1)[0]) for j in range(a.k)]); stab.to_csv(od / "stability.csv", index=False)
    print(stab.round(3).to_string(index=False), flush=True)
    Vv, Lv, bb = V[valid].astype(np.float64), L[valid].astype(np.float64), S.boot(); fv = fold[valid]; rows = []
    def score(name, oof, family, seconds):
        for j in range(a.k):
            r = K.r2_ci_chrom(bb, Vv[:, j], oof[:, j], chrom)
            rows.append(dict(arm=name, family=family, pc=j + 1, r2=r[0], ci_lo=r[1], ci_hi=r[2], corr2_test_loading=float(np.corrcoef(oof[:, j], Lv[:, j])[0, 1] ** 2), seconds=seconds))
    def ridge_all(getZ, name, family):
        t = time.time(); oof = np.full(Vv.shape, np.nan)
        for f in range(5):
            te, o_ = probe_pcs(getZ(f), Vv, fv, f); oof[te] = o_; print(name, f"step {f + 1}/5", flush=True)
        score(name, oof, family, time.time() - t)
    C4 = S.composition(U, a.kmax_lin, od25); S.comp_selfcheck(C4, a.kmax_lin); ridge_all(lambda f: S.comp_design(C4, U, f, a.pca_dim, a.n_fit, od25)[valid], "composition", "composition")
    if not a.no_trees:
        C5 = S.composition(U, a.kmax_tree, od31)[valid]; t = time.time(); oof = np.full(Vv.shape, np.nan); n = 0
        for f in range(5):
            te = np.flatnonzero(fv == f)
            for j in range(a.k):
                oof[te, j] = R31.fit_predict(C5, Vv[:, j], fv, [f], te, a); n += 1; print(f"trees step {n}/{5 * a.k}", flush=True)
        score("trees_kmer", oof, "trees", time.time() - t); del C5
    for arm in a.arms if a.arms is not None else list(S.ARMS) + list(S.ENCODE):  # `--arms` with no names: composition (+trees) only
        store = S.load_store(arm); X = store.load(ids)
        ridge_all(lambda f: S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, od25))[valid], arm, S.FAMILY[arm]); del X
    R = pd.DataFrame(rows); old = S.OUT / "r19" / "results.csv"
    if S.SUF and not a.smoke and old.exists():  # rows of arms not recomputed here (representations, trees) are composition-independent: carried over from the k4 run
        o = pd.read_csv(old); R = pd.concat([R, o[~o.arm.isin(R.arm.unique())]], ignore_index=True)
    R.to_csv(od / "results.csv", index=False)
    piv = R.pivot(index="pc", columns="arm", values="r2").round(3); st = stab.set_index("pc")[["train_var_share", "loading_corr_train_test"]].round(3)
    mean_r2 = R.groupby("arm").r2.mean().round(3).to_string()
    (od / "summary.md").write_text(
        "# R19 co-methylation probe\n\nR2 (chromosome-held-out) of predicting each CpG's loading on training-patient sample PC j from the embedding (CIs in results.csv); "
        "stability = Pearson r between the training loading and the test-patient loading on the same axis.\n\n```\n" + piv.to_string() + "\n```\n\nMean R2 over the PCs:\n\n```\n" + mean_r2
        + "\n```\n\nStability and variance share per PC:\n\n```\n" + st.to_string() + "\n```\n")
    print((od / "summary.md").read_text()); print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
