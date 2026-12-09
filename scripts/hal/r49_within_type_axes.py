#!/usr/bin/env python3
"""R49: co-variation probe on within-type residual axes, with a global-centring control on the same TCGA cohort.

Cohort: TCGA patients of the paper split whose tumour type has >= 10 training patients (32 types, as R18/R40); all 408,399 array CpGs.
  --centring type   : r_sj = beta_sj - mu_{j,t(s)}, mu_jt = training mean of type t on observed values (R18 type_prior.npz, NaN if < 3 observed)
  --centring global : r_sj = beta_sj - mu_j, mu_j = training mean of the same cohort (R19 centring, restricted cohort)
Missing values (and cells whose type mean is NaN) -> 0 after centring. Top-10 PCs of the training residuals, no per-CpG standardisation (R19).
Test patients: centred with the TRAINING means, used only for axis stability (R19 test_loadings).
Probe (R44): targets = loading V[c, j] and V[c, j] / SD_c (SD = pooled within-type residual SD for type, total SD for global); baseline = R41 trees on
(mu, mu(1-mu), SD); per arm: embedding alone (ridge on PCA-512) and resid = baseline + ridge on the baseline residual; chromosome folds, shared chromosome bootstrap.
Replicates are saved (reps_<arm>.npz) so arms and centrings can be compared with paired differences.
Run from the benchmark root:  PYTHONPATH=scripts/hal python scripts/hal/r49_within_type_axes.py --centring type|global ;  ... --summary
Outputs outputs/paper_state_info_v1/r49/<centring>/ and r49/summary.md.
"""
import argparse
import json

import numpy as np
import pandas as pd

import r19_covariation_probe as PCA
import r41_r40_sd_vs_mean as B
import r44_loading_vs_mean as E
import state_info_cohort as K
import state_info_common as S

ARMS = ["composition", "regulatory_raw2492", "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "caduceus_ph_locus",
        "ntv3_post_latent_native", "alphagenome_locus", "enformer_latent_native", "sei_latent_native"]
GROUP = {"composition": "composition", "regulatory_raw2492": "measured chromatin", "cpgpt_large_locus": "methylation model", "deepcpg_dna_locus": "methylation model",
         "ntv3_pre_latent_native": "genomic FM", "caduceus_ph_locus": "genomic FM", "ntv3_post_latent_native": "S2F", "alphagenome_locus": "S2F",
         "enformer_latent_native": "S2F", "sei_latent_native": "S2F", "ntv3_v2_pre": "genomic FM", "ntv3_v2_post": "S2F"}  # v2 arms only via --arms (R55)
ROOT = S.OUT / S.name("r49")
V1 = S.OUT / "within_type_axes_v1"  # first run of the type centring (same code path); self-check target


def setup():
    U = S.universe(); ids = U.cpg_idx.to_numpy(); ok = U.valid.to_numpy()
    hids = K.h5_cpg(); o = np.argsort(hids); cols = o[np.searchsorted(hids[o], ids)]; assert np.array_equal(hids[cols], ids)
    return U, ids, ok, cols


def axes(centring, out, U, ids, ok, cols):
    train, test = K.patients(); types = K.tumour_types()
    pr = np.load(S.OUT / "r18/type_prior.npz")
    keep = (pr["ntrain"] >= 10) & np.char.startswith(pr["names"].astype(str), "TCGA")
    names = pr["names"][keep].astype(str); means = pr["prior"][keep][:, cols]
    tr = train[np.isin(types[train], names)]; te = test[np.isin(types[test], names)]
    assert [int((types[tr] == n).sum()) for n in names] == list(pr["ntrain"][keep])
    assert not np.isin(tr, te).any()
    load = lambda rows: np.concatenate([x for _, x in K.beta_rows(rows, cols, block=128)])  # noqa: E731  rows are sorted -> same order
    X = load(tr); ttr = np.searchsorted(names, types[tr]); nt = len(names)
    obs = np.isfinite(X); mfin = np.isfinite(means)
    usable = obs & mfin[ttr]  # observed cells whose type mean exists (the v1 definition of mu and of the residual cells)
    n = usable.sum(0); mu = np.where(usable, X, 0).sum(0, dtype="float64") / np.maximum(n, 1)
    diag = dict(centring=centring, train=len(tr), test=len(te), types=names.tolist(), ntrain=pr["ntrain"][keep].tolist(), sites=len(ids), probe_sites=int(ok.sum()),
                train_missing_frac=float(1 - obs.mean()), type_site_nan_mean=int((~mfin).sum()), type_site_total=int(mfin.size),
                type_site_nan_mean_probe=int((~mfin[:, ok]).sum()), cells_observed_but_type_mean_nan=int((obs & ~mfin[ttr]).sum()))
    if centring == "type":
        res_mean = np.full((nt, len(ids)), np.nan)
        for k in range(nt):
            sel = np.flatnonzero(ttr == k); blk = X[sel] - means[k]; X[sel] = blk
            m = np.isfinite(blk); c = m.sum(0); res_mean[k] = np.where(c > 0, np.where(m, blk, 0).sum(0, dtype="float64") / np.maximum(c, 1), np.nan)
        a = np.abs(res_mean[np.isfinite(res_mean)])
        diag.update(residual_mean_abs_max=float(a.max()), residual_mean_abs_p999=float(np.quantile(a, 0.999)), residual_mean_combos=int(a.size))
        assert a.max() < 1e-4, f"training residual mean not ~0: {a.max()}"
        X[~usable] = np.nan  # cells with no type mean are excluded (-> 0)
        ss = np.where(usable, X, 0) ** 2
        sd = np.sqrt(ss.sum(0, dtype="float64") / np.maximum(n - mfin.sum(0), 1)); del ss  # pooled within-type SD (v1 definition)
        centre = None
    else:
        X -= mu.astype(np.float32)
        nobs = obs.sum(0); sd = np.sqrt(np.nansum(X.astype(np.float64) ** 2, 0) / np.maximum(nobs - 1, 1))  # total SD around the cohort mean
        cm = np.nanmean(X, 0); diag.update(residual_mean_abs_max=float(np.nanmax(np.abs(cm[ok]))))
        centre = mu.astype(np.float32)
    del obs, usable
    np.nan_to_num(X, copy=False, nan=0.0)
    assert np.all(sd[ok] > 0)
    diag["train_total_ss"] = float(sum(float((X[i:i + 500].astype(np.float64) ** 2).sum()) for i in range(0, len(X), 500)))
    V, _, shares = PCA.sample_pca(X, 10); del X
    Xt = load(te)
    diag["test_missing_frac"] = float(1 - np.isfinite(Xt).mean())
    if centring == "type":
        tte = np.searchsorted(names, types[te])
        for k in range(nt):
            sel = np.flatnonzero(tte == k); Xt[sel] = Xt[sel] - means[k]
    L, tsh = PCA.test_loadings(Xt, np.zeros(len(ids), np.float32) if centre is None else centre, V); del Xt
    st = pd.DataFrame(dict(pc=np.arange(1, 11), train_share=shares, test_share=tsh,
                           stability=[np.corrcoef(V[ok, j], L[ok, j])[0, 1] for j in range(10)],
                           slope_test_on_train=[np.polyfit(V[ok, j], L[ok, j], 1)[0] for j in range(10)]))
    st.to_csv(out / "axes.csv", index=False); (out / "cohort.json").write_text(json.dumps(diag, indent=2))
    np.savez(out / "targets.npz", V=V, L=L, sd=sd, mu=mu)
    print(json.dumps(diag)[:2000], "\n", st.to_string(index=False), flush=True)


def reps(y, p, chrom, bb):
    return np.stack([K.r2_ci_chrom(bb, y[:, j], p[:, j], chrom)[3] for j in range(y.shape[1])])  # (10, n_boot)


def run(centring):
    out = ROOT / centring; out.mkdir(parents=True, exist_ok=True)
    if S.SUF:  # composition-independent files (axes, targets, baselines, other arms) from the k4 run; the composition arm is recomputed
        S.link_unchanged(out, ROOT.with_name(ROOT.name.removesuffix(S.SUF)) / centring, ("*.npz", "*.csv", "*.json"))
        (out / "results.csv").unlink(missing_ok=True)
    U, ids, ok, cols = setup(); fold = U.fold.to_numpy(); fv = fold[ok]; chrom = U.chrom.to_numpy()[ok]
    if not (out / "targets.npz").exists():
        axes(centring, out, U, ids, ok, cols)
    z = np.load(out / "targets.npz"); v, sd, mu = z["V"], z["sd"], z["mu"]
    if centring == "type" and (V1 / "targets.npz").exists():  # self-check: same axes as the first run
        v1 = np.load(V1 / "targets.npz")["V"]; c = [abs(np.corrcoef(v[ok, j], v1[ok, j])[0, 1]) for j in range(10)]
        print("SELFCHECK axes vs v1 |r|:", np.round(c, 6), flush=True); assert min(c) > 0.999
    Y = np.column_stack([v, v / np.maximum(sd[:, None], 1e-15)]); F = np.column_stack([mu, mu * (1 - mu), sd])
    cache = out / "baseline.npz"
    if not cache.exists():
        pred = B.baseline_folds(F, Y, ok, fold); np.savez(cache, **{str(f): x[ok].astype("float32") for f, x in pred.items()})
    bf = dict(np.load(cache)); y = Y[ok]; base = np.empty_like(y)
    for f in range(5):
        base[fv == f] = bf[str(f)][fv == f]
    od25 = S.outdir("r25", False); bb = S.boot()
    if not (out / "reps_baseline.npz").exists():
        np.savez(out / "reps_baseline.npz", raw=reps(y[:, :10], base[:, :10], chrom, bb), std=reps(y[:, 10:], base[:, 10:], chrom, bb))
    for arm in ARMS:
        file = out / f"arm_{arm}.csv"
        if file.exists():
            continue
        if arm == "composition":
            x = S.composition(U, 4, od25); store = None
        else:
            store = S.load_store(arm); x = store.load(ids)
        emb = np.empty_like(y); resid = emb.copy()
        for f in range(5):
            cdir = S.OUT / ("r34/r25" + S.SUF) if arm.startswith("caduceus") else od25
            proj = S.comp_design(x, U, f, 512, 60000, od25) if store is None else S.project(x, S.pca_fold(arm, store, U, f, 512, 60000, cdir))
            b = bf[str(f)]
            idx, p, _ = S.ridge_fold(proj[ok], np.column_stack([y, y - b]), fv, f)
            emb[idx] = p[:, :20]; resid[idx] = b[idx] + p[:, 20:]
            del proj
        del x
        T = {"raw": y[:, :10], "std": y[:, 10:]}
        pred = {k: {nm: t[:, sl] for nm, t in [("baseline", base), ("embedding", emb), ("resid", resid)]} for k, sl in [("raw", slice(0, 10)), ("std", slice(10, 20))]}
        R = pd.DataFrame(E.score(arm, pred, T, chrom, bb))
        if centring == "type" and (V1 / file.name).exists() and not (S.SUF and arm == "composition"):  # self-check vs the first run (k4 composition only)
            d = np.abs(R.value.to_numpy() - pd.read_csv(V1 / file.name).value.to_numpy()).max(); print(f"SELFCHECK {arm} vs v1: max diff {d:.2e}", flush=True); assert d < 1e-4
        np.savez(out / f"reps_{arm}.npz", **{f"{k}_{nm}": reps(T[k], pred[k][nm], chrom, bb) for k in T for nm in ("embedding", "resid")})
        R.to_csv(file, index=False); print("done", arm, flush=True)
    pd.concat([pd.read_csv(f) for f in sorted(out.glob("arm_*.csv"))]).to_csv(out / "results.csv", index=False)


def ci(r):
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def summary(C=("global", "type"), table_only=False):
    A, B = C
    U, ids, ok, cols = setup(); M = {}
    for c in C:
        z = np.load(ROOT / c / "targets.npz"); M[c] = dict(V=z["V"][ok], ax=pd.read_csv(ROOT / c / "axes.csv"), co=json.loads((ROOT / c / "cohort.json").read_text()),
                                                         base=np.load(ROOT / c / "reps_baseline.npz"))
    r19 = np.load(S.OUT / S.name("r19") / "loadings.npz")["V"][ok]
    corr = lambda A, Bm: np.abs(np.corrcoef(A.T, Bm.T)[:10, 10:])  # noqa: E731
    ang = lambda A, Bm: np.linalg.svd(np.linalg.qr(A)[0].T @ np.linalg.qr(Bm)[0], compute_uv=False)  # noqa: E731  cosines of principal angles
    rows, pair, delta = [], [], []
    pts = {}  # (c, ts, arm, variant) -> (10,) point R2 ; reps (10, nb)
    for c in C:
        for ts in ("raw", "std"):
            pts[c, ts, "baseline"] = M[c]["base"][ts]
            for arm in ARMS:
                z = np.load(ROOT / c / f"reps_{arm}.npz"); res = pd.read_csv(ROOT / c / f"arm_{arm}.csv")
                for vnt in ("embedding", "resid"):
                    pts[c, ts, arm, vnt] = z[f"{ts}_{vnt}"]
                    pts[c, ts, arm, vnt, "pt"] = res[(res.tset == ts) & (res.variant == vnt) & (res.metric == "r2") & (res.pc != "mean")].sort_values("pc", key=lambda s: s.astype(int)).value.to_numpy()
                pts[c, ts, "baseline", "pt"] = res[(res.tset == ts) & (res.variant == "baseline") & (res.metric == "r2") & (res.pc != "mean")].sort_values("pc", key=lambda s: s.astype(int)).value.to_numpy()
    for c in C:
        for ts in ("raw", "std"):
            bpt, brep = pts[c, ts, "baseline", "pt"], pts[c, ts, "baseline"]
            for arm in ARMS:
                ipt = pts[c, ts, arm, "resid", "pt"] - bpt; irep = pts[c, ts, arm, "resid"] - brep
                lo_ax = np.percentile(irep, 2.5, axis=1); loo = [np.delete(ipt, j).mean() for j in range(10)]
                rows.append(dict(centring=c, tset=ts, arm=arm, group=GROUP[arm], r2_embedding=pts[c, ts, arm, "embedding", "pt"].mean(), r2_baseline=bpt.mean(),
                                 r2_baseline_plus_emb=pts[c, ts, arm, "resid", "pt"].mean(), increment=ipt.mean(), inc_lo=ci(irep.mean(0))[0], inc_hi=ci(irep.mean(0))[1],
                                 axes_ci_above0=int((lo_ax > 0).sum()), top_axis=int(np.argmax(ipt)) + 1, top_axis_share=float(ipt.max() / ipt.sum()) if ipt.sum() > 0 else np.nan,
                                 top2_share=float(np.sort(ipt)[-2:].sum() / ipt.sum()) if ipt.sum() > 0 else np.nan, min_leave_one_axis_out=float(min(loo)),
                                 **{f"inc_pc{j + 1}": ipt[j] for j in range(10)}))
                for arm2 in ([] if table_only else ARMS):
                    if arm2 <= arm:
                        continue
                    d = (pts[c, ts, arm, "resid"] - pts[c, ts, arm2, "resid"]).mean(0); dp = (pts[c, ts, arm, "resid", "pt"] - pts[c, ts, arm2, "resid", "pt"]).mean()
                    pair.append(dict(centring=c, tset=ts, A=arm, B=arm2, inc_A_minus_B=dp, lo=ci(d)[0], hi=ci(d)[1]))
            if table_only:
                continue
            g = {k: [a for a in ARMS if GROUP[a] == k] for k in set(GROUP.values())}
            gm = lambda k, key: np.mean([pts[(c, ts, a, "resid") + key] for a in g[k]], 0)  # noqa: E731
            for k in ("genomic FM", "methylation model", "measured chromatin", "composition"):
                d = (gm("S2F", ()) - gm(k, ())).mean(0); dp = (gm("S2F", ("pt",)) - gm(k, ("pt",))).mean()
                pair.append(dict(centring=c, tset=ts, A="S2F (mean of 4)", B=k, inc_A_minus_B=dp, lo=ci(d)[0], hi=ci(d)[1]))
    if table_only:  # R55: per-arm table (increment + CI) for a --arms subset; no group / paired / delta tables
        pd.DataFrame(rows).to_csv(ROOT / "table.csv", index=False); return
    for ts in ("raw", "std"):
        for arm in ARMS + ["S2F (mean of 4)"]:
            sel = [arm] if arm in ARMS else [a for a in ARMS if GROUP[a] == "S2F"]
            def inc(c, key=()):
                return np.mean([pts[(c, ts, a, "resid") + key] for a in sel], 0) - (pts[c, ts, "baseline", "pt"] if key else pts[c, ts, "baseline"])
            def emb(c, key=()):
                return np.mean([pts[(c, ts, a, "embedding") + key] for a in sel], 0)
            for q, fn in (("increment", inc), ("r2_embedding", emb)):
                d = (fn(B) - fn(A)).mean(0); dp = (fn(B, ("pt",)) - fn(A, ("pt",))).mean()
                delta.append(dict(tset=ts, arm=arm, quantity=q, b_minus_a=dp, lo=ci(d)[0], hi=ci(d)[1]))
        d = (pts[B, ts, "baseline"] - pts[A, ts, "baseline"]).mean(0)
        delta.append(dict(tset=ts, arm="baseline", quantity="r2_baseline", b_minus_a=(pts[B, ts, "baseline", "pt"] - pts[A, ts, "baseline", "pt"]).mean(), lo=ci(d)[0], hi=ci(d)[1]))
    grp = {k: [a for a in ARMS if GROUP[a] == k] for k in set(GROUP.values())}
    for ts in ("raw", "std"):  # change of the S2F gap over each group between the two schemes, paired
        def gap(c, k, key=()):
            m = lambda q: np.mean([pts[(c, ts, a, "resid") + key] for a in grp[q]], 0)  # noqa: E731
            return m("S2F") - m(k)
        for k in ("genomic FM", "methylation model", "measured chromatin", "composition"):
            d = (gap(B, k) - gap(A, k)).mean(0); dp = (gap(B, k, ("pt",)) - gap(A, k, ("pt",))).mean()
            delta.append(dict(tset=ts, arm=f"gap S2F - {k}", quantity="increment", b_minus_a=dp, lo=ci(d)[0], hi=ci(d)[1]))
    T, P, D = pd.DataFrame(rows), pd.DataFrame(pair), pd.DataFrame(delta)
    T.to_csv(ROOT / "table.csv", index=False); P.to_csv(ROOT / "paired.csv", index=False); D.to_csv(ROOT / "b_minus_a.csv", index=False)
    cm = corr(M[B]["V"], M[A]["V"]); cr = corr(M[A]["V"], r19)
    between = 1 - M[B]["co"]["train_total_ss"] / M[A]["co"]["train_total_ss"]
    f3 = lambda d: d.round(3).to_string(index=False)  # noqa: E731
    wide = T.pivot_table(index=["tset", "arm"], columns="centring", values=["r2_embedding", "r2_baseline_plus_emb", "increment", "inc_lo", "inc_hi"]).round(3)
    txt = [f"# {ROOT.name}: {B} vs {A} residual axes (same TCGA patients)\n",
           f"Cohort: {M[B]['co']['train']} training / {M[B]['co']['test']} test TCGA patients, {len(M[B]['co']['types'])} types (>= 10 training patients), "
           f"{M[B]['co']['probe_sites']} CpGs in the probe. Share of the {A}-centred training variance removed by {B}: {between:.3f}.",
           f"Missing: train {M[B]['co']['train_missing_frac']:.4f}, test {M[B]['co']['test_missing_frac']:.4f} of cells (-> 0 after centring); site x type means NaN (< 3 observed): "
           f"{M[B]['co']['type_site_nan_mean']} of {M[B]['co']['type_site_total']} ({M[B]['co']['type_site_nan_mean_probe']} on probe CpGs), "
           f"{M[B]['co']['cells_observed_but_type_mean_nan']} observed cells excluded. Max |training residual mean| over {M[B]['co']['residual_mean_combos']} site x type combos: "
           f"{M[B]['co']['residual_mean_abs_max']:.2e}.\n",
           "## Axes\n", f"{B} (share of its residual variance):\n```\n" + f3(M[B]["ax"]) + "\n```",
           f"{A} (share of its residual variance):\n```\n" + f3(M[A]["ax"]) + "\n```",
           f"Top-10 share: {B} {M[B]['ax'].train_share.sum():.3f} (test {M[B]['ax'].test_share.sum():.3f}); {A} {M[A]['ax'].train_share.sum():.3f} (test {M[A]['ax'].test_share.sum():.3f}).",
           f"|r| between loadings, rows {B} PCs 1-10, columns {A} PCs 1-10:\n```\n" + pd.DataFrame(cm, index=range(1, 11), columns=range(1, 11)).round(2).to_string() + "\n```",
           f"Principal-angle cosines, {B} vs {A} 10-d loading subspaces: " + str(np.round(ang(M[B]["V"], M[A]["V"]), 3).tolist()),
           f"{A} vs R19 (full cohort): best |r| per PC " + str(np.round(cr.max(1), 3).tolist()) + "; principal-angle cosines "
           + str(np.round(ang(M[A]["V"], r19), 3).tolist()) + "\n",
           "## Probe, mean over the 10 axes (increment = baseline+embedding minus baseline, 95% chromosome-bootstrap CI)\n```\n" + wide.to_string() + "\n```",
           f"## Is the advantage spread over axes? ({B})\n```\n" + f3(T[T.centring == B][["tset", "arm", "increment", "axes_ci_above0", "top_axis", "top_axis_share", "top2_share", "min_leave_one_axis_out"]]) + "\n```",
           f"Per-axis increments, {B}, raw:\n```\n" + f3(T[(T.centring == B) & (T.tset == "raw")][["arm"] + [f"inc_pc{j}" for j in range(1, 11)]]) + "\n```",
           f"## {B} minus {A} (paired, same chromosome bootstrap)\n```\n" + f3(D) + "\n```",
           "## S2F (mean of 4) minus each group, increment\n```\n" + f3(P[P.A == "S2F (mean of 4)"]) + "\n```",
           "All pairwise arm differences in paired.csv.\n"]
    (ROOT / "summary.md").write_text("\n".join(txt)); print("\n".join(txt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--centring", choices=["type", "global"]); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--arms", nargs="*", help="R55: only these arms (names as in ARMS/GROUP or the registered ntv3_v2_* arms)")
    ap.add_argument("--table-only", action="store_true", help="with --summary and --arms: write only table.csv for those arms")
    a = ap.parse_args()
    if a.arms:
        ARMS[:] = a.arms
    summary(table_only=a.table_only) if a.summary else run(a.centring)  # R51 calls summary(("type", "purity")) with ROOT = r51
