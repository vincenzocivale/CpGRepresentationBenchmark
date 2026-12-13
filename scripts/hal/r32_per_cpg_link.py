#!/usr/bin/env python3
"""R32 per-CpG link: is the S2F imputation gain larger where the embedding holds more beyond-composition information?

Advantage of an embedding at CpG c (target = train-patient mean beta, and separately across-sample SD; both from the R25 files):
    adv(c) = (y_c - comp_oof_c)^2 - (y_c - arm_oof_c)^2
with comp_oof / arm_oof the chromosome-held-out R25 ridge predictions (outputs/.../r25/oof_*.npz, 405,786 valid CpGs): positive = the embedding
predicts the CpG's state better than k<=4 composition. Composition has zero advantage by construction (asserted). The advantage uses TRAIN-patient
targets only, so it is independent of the TEST-patient imputation errors it is compared with.
Binners (each with the imputation contrast it is read against; gain = relative MSE change, negative = the S2F side is better):
    adv_<arm>             arm in the 4 S2F + ENCODE raw2492, contrast <arm> vs CpGPT large (methylation FM)
    adv_s2f_mean          mean advantage of the 4 S2F arms, contrast S2F-mean vs CpGPT
    adv_s2f_minus_cpgpt   S2F-mean advantage minus CpGPT advantage, same contrast
    random                random score (placebo), same contrast;  composition: zero advantage (sanity, not binned)
CpGs are cut into ten equal-size bins (ordinal rank of advantage) over all CpGs and, separately, inside each island-context x variability-tertile cell
(ctx_x_var of error_anatomy_genomic.py). Per bin: MSE of both sides on the saved one-shot TEST predictions (24 frozen runs, seed mean, mask 0.50;
S2F-mean MSE = mean of the arms' MSEs) and relative MSE change with a paired bootstrap over test samples (1,000 draws shared by all bins).
Spearman rho(bin index, relative MSE change): negative = the gain grows with the advantage; CI from the same bootstrap draws.
Outputs outputs/paper_state_info_v1/r32/{bins,spearman}.csv + summary.md.   python scripts/hal/r32_per_cpg_link.py [--smoke] [--boot 1000]
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import state_info_cohort as K
import state_info_common as S

S2F = ["enformer_latent_native", "sei_latent_native", "alphagenome_locus", "ntv3_post_latent_native"]
REF = "cpgpt_large_locus"
NB = 10
TARGETS = ("mean_beta", "sd_beta")  # columns 0 / 1 of the R25 oof files
# shortcut: the advantage is a single squared-error difference per CpG (noisy); deciles mix signal and noise, so rho is attenuated, not biased upward


def spearman_rows(rel):
    """Spearman rho between bin index and each row of rel (B, nb); NaN if any bin is undefined."""
    ok = np.isfinite(rel).all(1); r = np.full(len(rel), np.nan)
    if ok.any():
        rk = rankdata(rel[ok], axis=1); x = np.arange(rel.shape[1]) + 1.0
        rk -= rk.mean(1, keepdims=True); x -= x.mean()
        r[ok] = (rk @ x) / np.sqrt((rk ** 2).sum(1) * (x ** 2).sum())
    return r


def assign_bins(score, member, nb=NB):
    """Bin (0..nb-1) of every column in `member` (bool, finite score) by ordinal rank of score; -1 elsewhere."""
    cols = np.flatnonzero(member & np.isfinite(score)); out = np.full(len(score), -1)
    out[cols[np.argsort(score[cols], kind="stable")]] = (np.arange(len(cols)) * nb) // len(cols)
    return out


def link(score, adv_for_mean, group, e2A, e2B, col, si, nsamp, W, ng):
    """bins table + spearman rows for one binner/target. group: cell per column (-1 none); entry arrays e2A/e2B (squared errors), col, si; W bootstrap counts."""
    rows, sp = [], []
    for g in range(-1, ng):  # -1 = all CpGs
        member = (group >= 0) if g < 0 else (group == g)
        bc = assign_bins(score, member); be = bc[col]; m = be >= 0
        St = K.per_sample(si[m], be[m], nsamp, NB, None, e2A[m], e2B[m])  # (nsamp, NB, 3)
        tot = np.tensordot(W, St, 1)  # (B, NB, 3)
        pt = St.sum(0); rel = lambda T: (T[..., 1] - T[..., 2]) / T[..., 2]  # noqa: E731
        r_pt, r_bs = rel(pt), rel(tot)
        lo, hi = K.percentile(r_bs)
        for b in range(NB):
            sel = bc == b
            rows.append(dict(group="all" if g < 0 else K.CTX_VAR_LABELS[g], bin=b + 1, n_cpg=int(sel.sum()), n_entries=int(pt[b, 0]),
                             adv_mean=float(np.nanmean(adv_for_mean[sel])) if sel.any() else np.nan, mse_S2F=pt[b, 1] / pt[b, 0],
                             mse_ref=pt[b, 2] / pt[b, 0], rel_delta_mse=r_pt[b], lo=lo[b], hi=hi[b]))
        rho = spearman_rows(np.vstack([r_pt[None], r_bs]))
        sp.append(dict(group="all" if g < 0 else K.CTX_VAR_LABELS[g], rho=rho[0], lo=np.nanpercentile(rho[1:], 2.5), hi=np.nanpercentile(rho[1:], 97.5)))
    return rows, sp


def selfcheck():
    """Planted: gain grows with advantage -> rho ~ -1 with CI below 0; gain independent of advantage -> CI covers 0; composition advantage is exactly 0."""
    rng = np.random.default_rng(0); ncol, ne, ns = 4000, 60000, 300
    col, si = rng.integers(0, ncol, ne), rng.integers(0, ns, ne); adv = rng.normal(size=ncol)
    e2B = 1 + 0.2 * rng.random(ne); W = K.boot_weights(ns, 200, 1); grp = np.zeros(ncol, int)
    for name, e2A, ok in (("planted", e2B * (1 - 0.5 / (1 + np.exp(-3 * adv[col]))), lambda r: r["rho"] < -0.9 and r["hi"] < 0),
                          ("null", e2B * 0.8 * (1 + 0.05 * rng.normal(size=ne)), lambda r: r["lo"] < 0 < r["hi"])):
        _, sp = link(adv, adv, grp, e2A, e2B, col, si, ns, W, 1)
        assert ok(sp[0]), (name, sp[0])
    y, c = rng.normal(size=100), rng.normal(size=100)
    assert ((y - c) ** 2 - (y - c) ** 2 == 0).all()  # composition vs itself
    print("selfcheck r32 ok", flush=True)


def oof_file(od25, arm):
    p = od25 / f"oof_{arm}.npz"  # R58: the folder of an NTv3-2026 run holds composition + v2 arms only; the others are read from the 2025 run (read-only)
    return p if p.exists() else S.ROOT / "outputs/paper_state_info_v1" / S.name("r25") / f"oof_{arm}.npz"


def advantages(U, h5cpg, od25):
    """{arm or 'composition': (n_h5_columns, 2) advantage for mean beta and SD, NaN where the CpG is not a valid R25 CpG}."""
    valid = U.valid.to_numpy(); ids = U.cpg_idx.to_numpy()[valid]; Y = U[["mean", "sd"]].to_numpy(np.float64)[valid]
    o = np.argsort(h5cpg); pos = o[np.searchsorted(h5cpg[o], ids)]; assert (h5cpg[pos] == ids).all()
    comp = np.load(od25 / "oof_composition.npz"); assert (comp["cpg_idx"] == ids).all()
    out = {}
    for arm in ["composition"] + S2F + [REF, "regulatory_raw2492"]:
        z = np.load(oof_file(od25, arm)); assert (z["cpg_idx"] == ids).all(), arm
        a = np.full((len(h5cpg), 2), np.nan); a[pos] = (Y - comp["oof"][:, :2]) ** 2 - (Y - z["oof"][:, :2]) ** 2; out[arm] = a
    assert np.nanmax(np.abs(out["composition"])) == 0, "composition advantage must be zero by construction"
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--v2", action="store_true", help="R58: NTv3-post 2026 (ntv3_v2_post, seed 17) in the S2F group instead of NTv3-post 2025")
    a = ap.parse_args()
    if a.v2:
        S2F[:] = [x if x != "ntv3_post_latent_native" else "ntv3_v2_post" for x in S2F]
    if a.smoke:
        a.boot = 20  # shortcut: smoke uses the real inputs with 20 bootstrap draws (timing and plumbing only; never for results)
    selfcheck()
    od, od25 = S.outdir("r32", a.smoke), S.OUT / S.name("r25")  # read-only: the complete R25 files (the smoke dir holds a 22k-CpG subset only)
    t0 = time.time(); U = S.universe(False); h5cpg = K.h5_cpg(); adv = advantages(U, h5cpg, od25)
    T = K.load_test_predictions(arms=S2F + [REF, "regulatory_raw2492"]); grp, _ = K.ctx_x_var(h5cpg)
    print(f"{len(T['t'])} test entries, {T['nsamp']} samples; inputs read in {time.time() - t0:.0f}s", flush=True)
    err2 = {k: (p - T["t"]) ** 2 for k, p in T["P"].items()}; e2B = err2[REF]; W = K.boot_weights(T["nsamp"], a.boot)
    s2f_adv = {t: np.nanmean([adv[k][:, t] for k in S2F], 0) for t in range(2)}
    binners = {f"adv_{k}": (lambda t, k=k: adv[k][:, t], [k]) for k in S2F + ["regulatory_raw2492"]}
    binners["adv_s2f_mean"] = (lambda t: s2f_adv[t], S2F)
    binners["adv_s2f_minus_cpgpt"] = (lambda t: s2f_adv[t] - adv[REF][:, t], S2F)
    rng = np.random.default_rng(17); rnd = rng.normal(size=len(h5cpg))
    binners["random"] = (lambda t: np.where(np.isfinite(adv[REF][:, t]), rnd, np.nan), S2F)
    bins, sp, n = [], [], 0
    for name, (fn, side) in binners.items():
        e2A = np.mean([err2[k] for k in side], 0)
        for t, tname in enumerate(TARGETS):
            sc = fn(t); r, s = link(sc, sc, grp, e2A, e2B, T["col"], T["si"], T["nsamp"], W, 12)
            bins += [dict(binner=name, target=tname, **x) for x in r]; sp += [dict(binner=name, target=tname, **x) for x in s]
            n += 1; print(f"step {n}/{len(binners) * 2}", flush=True)
    B, P = pd.DataFrame(bins), pd.DataFrame(sp)
    B.to_csv(od / "bins.csv", index=False); P.to_csv(od / "spearman.csv", index=False)
    piv = P[P.group == "all"].assign(txt=lambda d: d.rho.round(2).astype(str) + " [" + d.lo.round(2).astype(str) + ", " + d.hi.round(2).astype(str) + "]").pivot(index="binner", columns="target", values="txt")
    cells = P[P.binner == "adv_s2f_minus_cpgpt"].pivot(index="group", columns="target", values="rho").round(2)
    dec = B[(B.binner == "adv_s2f_mean") & (B.target == "mean_beta") & (B.group == "all")][["bin", "adv_mean", "rel_delta_mse", "lo", "hi"]].round(3)
    (od / "summary.md").write_text(
        "# R32 per-CpG link\n\nSpearman rho (bin index of embedding advantage over composition vs relative MSE change S2F - CpGPT; negative = larger gain where the "
        "embedding holds more beyond-composition information), all CpGs, [95% CI, bootstrap over test samples]:\n\n```\n" + piv.to_string()
        + "\n```\n\nrho by island-context x variability cell, binner adv_s2f_minus_cpgpt:\n\n```\n" + cells.to_string()
        + "\n```\n\nDeciles of the S2F-mean advantage (mean beta), all CpGs:\n\n```\n" + dec.to_string(index=False) + "\n```\n\nbins.csv has every bin, cell and binner.\n")
    print((od / "summary.md").read_text()); print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
