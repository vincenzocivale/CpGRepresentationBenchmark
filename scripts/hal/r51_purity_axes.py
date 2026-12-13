#!/usr/bin/env python3
"""R51: within-type residual axes with and without a linear purity adjustment, on the same TCGA patients.

Patients: the R49 cohort (32 types, >= 10 training patients) restricted to those with an ABSOLUTE purity linked by r51_link/validated.tsv
(unique vial, blind double fingerprint retrieval): 4,695 train / 594 test. Per CpG j and type t, fitted on the training patients' observed values only:
  --scheme type   : r = beta - a_jt                      (a_jt = training mean of the subset)
  --scheme purity : r = beta - a_jt - b_jt * purity      (per-CpG, per-type OLS on purity)
Same coefficients applied to test patients (their own purity). Fits need >= 3 observed training values (else the cells -> 0, as R49); b = 0 if purity is
constant. Everything downstream (top-10 PCs without standardisation, test stability, R44 probe with baseline mu, mu(1-mu), pooled residual SD, 10 arms,
saved bootstrap replicates, paired summary) is R49 code. Outputs outputs/paper_state_info_v1/r51/{type,purity}/ and r51/summary.md.
  PYTHONPATH=scripts/hal python scripts/hal/r51_purity_axes.py --scheme type|purity ;  ... --summary
"""
import argparse
import json

import numpy as np
import pandas as pd

import r19_covariation_probe as PCA
import r49_within_type_axes as R49
import state_info_cohort as K
import state_info_common as S


def cohort():
    v = pd.read_csv(S.OUT / "r51_link/validated.tsv", sep="\t"); train, test = K.patients(); types = K.tumour_types()
    assert not v.row.duplicated().any() and (types[v.row.to_numpy()] == v.type.to_numpy()).all()
    pr = np.load(S.OUT / "r18/type_prior.npz"); keep = (pr["ntrain"] >= 10) & np.char.startswith(pr["names"].astype(str), "TCGA")
    names = pr["names"][keep].astype(str); pur = np.full(len(types), np.nan); pur[v.row.to_numpy()] = v.purity.to_numpy()
    tr = train[np.isin(types[train], names) & np.isfinite(pur[train])]; te = test[np.isin(types[test], names) & np.isfinite(pur[test])]
    assert (len(tr), len(te)) == (4695, 594) and not np.isin(tr, te).any(), (len(tr), len(te))
    return names, types, pur, tr, te


def fit_apply(X, ttr, p, nt, purity):
    """In place: X (train) -> residuals. Returns coefficients a, b (nt x sites), n observed, diagnostics."""
    a = np.full((nt, X.shape[1]), np.nan, np.float32); b = np.zeros_like(a); nobs = np.zeros((nt, X.shape[1]), np.int32); chk_m, chk_p = 0.0, 0.0
    for k in range(nt):
        sel = np.flatnonzero(ttr == k); Xk = X[sel]; M = np.isfinite(Xk); Mf = M.astype(np.float64); pk = p[sel].astype(np.float64)
        n = M.sum(0); X0 = np.where(M, Xk, 0).astype(np.float64); Sb = X0.sum(0)
        if purity:
            Sp = pk @ Mf; Spp = (pk ** 2) @ Mf; Spb = pk @ X0; den = n * Spp - Sp ** 2
            bk = np.where(den > 1e-9 * np.maximum(n, 1) ** 2, (n * Spb - Sp * Sb) / np.where(den > 0, den, 1), 0.0)
        else:
            Sp = np.zeros(X.shape[1]); bk = np.zeros(X.shape[1])
        ak = (Sb - bk * Sp) / np.maximum(n, 1); ak[n < 3] = np.nan
        a[k], b[k], nobs[k] = ak, bk, n
        R = Xk - ak.astype(np.float32) - np.outer(pk, bk).astype(np.float32); X[sel] = R
        Rm = np.where(np.isfinite(R), R, 0).astype(np.float64); good = n >= 3
        chk_m = max(chk_m, float(np.abs(Rm.sum(0)[good] / n[good]).max())); chk_p = max(chk_p, float(np.abs((pk @ Rm)[good] / n[good]).max()))
    return a, b, nobs, chk_m, chk_p


def axes(scheme, out, U, ids, ok, cols):
    names, types, pur, tr, te = cohort(); nt = len(names); purity = scheme == "purity"
    load = lambda rows: np.concatenate([x for _, x in K.beta_rows(rows, cols, block=128)])  # noqa: E731
    X = load(tr); ttr = np.searchsorted(names, types[tr]); obs = np.isfinite(X)
    a, b, nobs, chk_m, chk_p = fit_apply(X, ttr, pur[tr], nt, purity)
    usable = obs & np.isfinite(a)[ttr]; n = usable.sum(0)
    raw_sum = np.zeros(len(ids))  # mu = training mean of the subset on usable cells (identical for both schemes)
    for k in range(nt):
        sel = np.flatnonzero(ttr == k); raw_sum += np.where(usable[sel], X[sel] + a[k] + np.outer(pur[tr][sel], b[k]), 0).sum(0, dtype="float64")
    mu = raw_sum / np.maximum(n, 1)
    X[~usable] = np.nan
    ss = np.nansum(X.astype(np.float64) ** 2, 0); npar = 2 if purity else 1
    sd = np.sqrt(ss / np.maximum(n - npar * np.isfinite(a).sum(0), 1))
    np.nan_to_num(X, copy=False, nan=0.0); assert np.all(sd[ok] > 0)
    assert chk_m < 1e-4 and (not purity or chk_p < 1e-4), (chk_m, chk_p)
    ntr = [int((ttr == k).sum()) for k in range(nt)]
    diag = dict(centring=scheme, train=len(tr), test=len(te), types=names.tolist(), ntrain=ntr, sites=len(ids), probe_sites=int(ok.sum()),
                train_missing_frac=float(1 - obs.mean()), type_site_nan_mean=int((~np.isfinite(a)).sum()), type_site_total=int(a.size),
                type_site_nan_mean_probe=int((~np.isfinite(a[:, ok])).sum()), cells_observed_but_type_mean_nan=int((obs & ~usable).sum()),
                residual_mean_abs_max=chk_m, residual_purity_cov_abs_max=chk_p, residual_mean_combos=int(np.isfinite(a).sum()),
                purity_train_mean=float(np.nanmean(pur[tr])), purity_test_mean=float(np.nanmean(pur[te])),
                purity_slope_abs_median_probe=float(np.median(np.abs(b[:, ok]))) if purity else 0.0)
    del obs, usable
    diag["train_total_ss"] = float(sum(float((X[i:i + 500].astype(np.float64) ** 2).sum()) for i in range(0, len(X), 500)))
    V, _, shares = PCA.sample_pca(X, 10); del X
    Xt = load(te); diag["test_missing_frac"] = float(1 - np.isfinite(Xt).mean()); tte = np.searchsorted(names, types[te])
    for k in range(nt):
        sel = np.flatnonzero(tte == k); Xt[sel] = Xt[sel] - a[k] - np.outer(pur[te][sel], b[k]).astype(np.float32)
    L, tsh = PCA.test_loadings(Xt, np.zeros(len(ids), np.float32), V); del Xt
    st = pd.DataFrame(dict(pc=np.arange(1, 11), train_share=shares, test_share=tsh, stability=[np.corrcoef(V[ok, j], L[ok, j])[0, 1] for j in range(10)],
                           slope_test_on_train=[np.polyfit(V[ok, j], L[ok, j], 1)[0] for j in range(10)]))
    st.to_csv(out / "axes.csv", index=False); (out / "cohort.json").write_text(json.dumps(diag, indent=2))
    np.savez(out / "targets.npz", V=V, L=L, sd=sd, mu=mu)
    print(json.dumps(diag)[:2500], "\n", st.to_string(index=False), flush=True)


def selfcheck():
    """OLS on a toy type with missing values: residuals have zero mean and zero covariance with purity; scheme type = plain centring."""
    rng = np.random.default_rng(0); p = rng.uniform(0.2, 0.9, 50); X = (0.3 + np.outer(p, rng.normal(0, 0.3, 40)) + rng.normal(0, 0.05, (50, 40))).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan; X0 = X.copy(); t = np.zeros(50, int)
    _, b, _, m, c = fit_apply(X, t, p, 1, True); assert m < 1e-5 and c < 1e-5, (m, c)
    j = 3; f = np.isfinite(X0[:, j]); assert abs(np.polyfit(p[f], X0[f, j], 1)[0] - b[0, j]) < 1e-4
    Y = X0.copy(); fit_apply(Y, t, p, 1, False); assert np.allclose(Y, X0 - np.nanmean(X0, 0), atol=1e-6, equal_nan=True)
    print("selfcheck r51 ok", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scheme", choices=["type", "purity"]); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--arms", nargs="*", help="R58: only these arms (the registered ntv3_v2_* arms are accepted)"); ap.add_argument("--table-only", action="store_true"); a = ap.parse_args()
    if a.arms: R49.ARMS[:] = a.arms
    R49.ROOT = S.OUT / S.name("r51"); R49.V1 = S.OUT / S.name("r51") / "_no_reference"; R49.axes = axes
    selfcheck()
    R49.summary(("type", "purity"), table_only=a.table_only) if a.summary else R49.run(a.scheme)
