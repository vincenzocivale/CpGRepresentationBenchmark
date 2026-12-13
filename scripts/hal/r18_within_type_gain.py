#!/usr/bin/env python3
"""R18 within-type gain: is the S2F imputation gain more than tumour-identity transfer?

Inputs: the saved one-shot TEST predictions (24 frozen runs, seed mean, mask 0.50, as error_anatomy_genomic.py) and the TCGA project of each patient.
Type prior q(c, tau) = mean beta of the TRAINING patients of tumour type tau at CpG c (>= 3 observed values); g(c) = the saved global training-mean
prior. Entries kept: test samples with a TCGA label whose type has >= --min-train training patients, CpGs with a finite q (same entries for every arm).
Per arm: skill against the global prior (1 - SSE/SSE_g, the paper's skill) and against the type prior (1 - SSE/SSE_q).
Split of the gain. With t' = t - g (target), p' = p - g (prediction), s = q - g (type shift of the prior), fit the slope a = sum(s p') / sum(s^2)
over the group; p' = a s + w with sum(s w) = 0 exactly. Then, exactly,
    SSE_g - SSE_A  =  [2a sum(t' s) - a^2 sum(s^2)]  +  [2 sum(t' w) - sum(w^2)]  =  between-type part + within-type part:
the between part is what the arm's prediction gains by moving along the type shift of the prior, the within part is everything else (cross term is zero
by construction of a). The S2F-minus-CpGPT gain (SSE_B - SSE_A, per entry) is the difference of the two parts of the two arms; share_between = between/total.
Groups: all entries and the 12 island-context x variability-tertile cells (a is re-fitted in each group, so the parts add up inside each group).
Paired bootstrap over test samples (1,000 draws shared by all statistics, as in error_anatomy_genomic.py).
Outputs outputs/paper_state_info_v1/r18/{arm_skill,gain_split}.csv + summary.md (type_prior.npz cached).
  python scripts/hal/r18_within_type_gain.py [--smoke] [--boot 1000] [--min-train 10]
"""
import argparse
import time

import numpy as np
import pandas as pd

import state_info_cohort as K
import state_info_common as S

S2F = ["enformer_latent_native", "sei_latent_native", "alphagenome_locus", "ntv3_post_latent_native"]
CPGPT, NTV3PRE = "cpgpt_large_locus", "ntv3_pre_latent_native"
CONTRASTS = [(a, CPGPT) for a in S2F + ["regulatory_raw2492"]] + [("S2F4", CPGPT), ("ntv3_post_latent_native", NTV3PRE)]  # S2F4 = mean over the 4 S2F arms
NAMES = ["n", "sse", "sse_g", "sse_q", "stp", "spp", "sts", "sss", "ssp"]
# shortcut: the type prior of rare types rests on few training patients (--min-train); the type prior is a per-CpG mean, not a fitted model


def stats_arrays(t, g, q, p):
    """Per-entry terms whose sums are the sufficient statistics (columns follow NAMES)."""
    tp, pp, s = t - g, p - g, q - g
    return [None, (t - p) ** 2, tp ** 2, (t - q) ** 2, tp * pp, pp * pp, tp * s, s * s, s * pp]


def derive(S9):
    """Quantities from sums (..., 9): mse, skills, between / within / total gain over the global prior (sum units)."""
    n, sse, sse_g, sse_q, stp, spp, sts, sss, ssp = np.moveaxis(S9, -1, 0)
    a = ssp / sss; total = 2 * stp - spp; between = 2 * a * sts - a * a * sss
    assert np.allclose(total, sse_g - sse, rtol=1e-6, atol=1e-9), "gain over the global prior must equal 2 sum(t'p') - sum(p'^2)"
    return dict(n=n, sse=sse, mse=sse / n, skill_g=1 - sse / sse_g, skill_q=1 - sse / sse_q, slope=a, total=total, between=between, within=total - between)


def contrast_rows(Sa, Sb, n_arms_a=None):
    """Contrast A (list of arms' sums, averaged) vs B: dict of arrays over the leading dims of the sums."""
    with np.errstate(invalid="ignore", divide="ignore"):  # share_between is 0/0 in bootstrap draws with no gain
        return _contrast(Sa, Sb)


def _contrast(Sa, Sb):
    da, db = [derive(x) for x in Sa], derive(Sb)
    avg = lambda k: np.mean([d[k] for d in da], 0)  # noqa: E731
    n = db["n"]; gain = (db["sse"] - avg("sse")) / n
    return dict(mse_A=avg("mse"), mse_B=db["mse"], rel_delta_mse=(avg("sse") - db["sse"]) / db["sse"], gain_mse=gain,
                between_mse=(avg("between") - db["between"]) / n, within_mse=(avg("within") - db["within"]) / n,
                share_between=(avg("between") - db["between"]) / (avg("total") - db["total"]),
                dskill_global=avg("skill_g") - db["skill_g"], dskill_type=avg("skill_q") - db["skill_q"])


def tables(T, arms, group, W, labels, boot_idx=None):
    """Per-sample sums per group for each arm -> (point sums, bootstrap sums), each (..., ng+1 groups incl. 'all', 9)."""
    ng = len(labels); out = {}
    for a in arms:
        St = K.per_sample(T["si"], group, T["nsamp"], ng, *stats_arrays(T["t"], T["prior"], T["q"], T["P"][a]))
        pt, bs = St.sum(0), np.tensordot(W, St, 1)  # (ng, 9), (B, ng, 9)
        out[a] = (np.concatenate([pt, pt.sum(0, keepdims=True)], 0), np.concatenate([bs, bs.sum(1, keepdims=True)], 1))
    return out


def report(T, labels, W):
    arms = list(T["P"]); R = tables(T, arms, T["grp"], W, labels); names = list(labels) + ["all"]
    rows_a = []
    for a in arms:
        d, db = derive(R[a][0]), derive(R[a][1])
        for gi, gname in enumerate(names):
            r = dict(arm=a, group=gname, n_entries=int(d["n"][gi]))
            for k in ("mse", "skill_g", "skill_q", "slope"):
                r[k] = d[k][gi]; r[k + "_lo"], r[k + "_hi"] = (float(x) for x in K.percentile(db[k][:, gi]))
            r["between_share_of_skill"] = d["between"][gi] / d["total"][gi]
            rows_a.append(r)
    rows_c = []
    pooled = {"S2F4": S2F, "S2F4v2": [x if x != "ntv3_post_latent_native" else "ntv3_v2_post" for x in S2F] if "ntv3_v2_post" in R else None}
    for A, B in CONTRASTS:
        side = pooled.get(A, [A])
        pt = contrast_rows([R[x][0] for x in side], R[B][0], len(side)); bs = contrast_rows([R[x][1] for x in side], R[B][1], len(side))
        for gi, gname in enumerate(names):
            r = dict(A=A, B=B, group=gname)
            for k, v in pt.items():
                r[k] = float(v[gi]); r[k + "_lo"], r[k + "_hi"] = (float(x) for x in K.percentile(bs[k][:, gi]))
            rows_c.append(r)
    return pd.DataFrame(rows_a), pd.DataFrame(rows_c)


def selfcheck():
    """Planted: truth = g + s + u + noise. A predicts g + s + 0.6u (within-type skill), B predicts g + s, C predicts g + 0.5s (half the type shift).
    A vs B: gain is all within-type (between ~ 0); B vs C: gain is all between-type (within ~ 0)."""
    rng = np.random.default_rng(0); n, ns = 80000, 400
    si = rng.integers(0, ns, n); g = rng.uniform(0.2, 0.8, n); s = rng.normal(0, 0.1, n); u = rng.normal(0, 0.1, n); t = g + s + u + rng.normal(0, 0.03, n)
    T = dict(t=t, prior=g, q=g + s, si=si, nsamp=ns, grp=np.zeros(n, int), P={"A": g + s + 0.6 * u, "B": g + s, "C": g + 0.5 * s, "D": g + s})
    R = tables(T, ["A", "B", "C", "D"], T["grp"], np.ones((1, ns)), ["x"])
    ab = contrast_rows([R["A"][0]], R["B"][0], 1); bc = contrast_rows([R["B"][0]], R["C"][0], 1); dd = contrast_rows([R["D"][0]], R["B"][0], 1)
    assert ab["gain_mse"][1] > 0.003 and abs(ab["between_mse"][1]) < 0.05 * ab["gain_mse"][1], ab
    assert bc["gain_mse"][1] > 0.001 and abs(bc["within_mse"][1]) < 0.05 * bc["gain_mse"][1], bc
    assert abs(dd["gain_mse"][1]) < 1e-12 and abs(dd["rel_delta_mse"][1]) < 1e-12  # identical predictions: no gain
    assert np.isclose(ab["between_mse"][1] + ab["within_mse"][1], ab["gain_mse"][1])
    assert np.isclose(derive(R["A"][0])["skill_q"][1], 1 - ((t - T["P"]["A"]) ** 2).sum() / ((t - g - s) ** 2).sum())
    print("selfcheck r18 ok", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-train", type=int, default=10)
    ap.add_argument("--extra-arms", nargs="*", default=[], help="further arms (saved TEST predictions in the frozen-panel layout) reported next to the 7 standard ones")
    ap.add_argument("--v2", action="store_true", help="R58: add the NTv3 2026 arms (test predictions, seed 17) and their contrasts; run with STATE_INFO_OUT=<new root>")
    a = ap.parse_args()
    if a.v2:
        a.extra_arms = ["ntv3_v2_pre", "ntv3_v2_post"]
        CONTRASTS.extend([("ntv3_v2_post", CPGPT), ("ntv3_v2_pre", CPGPT), ("ntv3_v2_post", "ntv3_v2_pre"), ("ntv3_v2_post", "ntv3_post_latent_native"), ("ntv3_v2_pre", NTV3PRE), ("S2F4v2", CPGPT)])  # S2F4v2 = S2F4 with ntv3_v2_post in place of ntv3_post (R58)
    selfcheck(); od = S.outdir("r18", a.smoke); t0 = time.time()
    train, test = K.patients(); types = K.tumour_types(); cpg = K.h5_cpg()
    if a.smoke:
        a.boot = 20; train = train[:600]  # shortcut: smoke = 600 training patients (type priors noisy), 20 draws; timing and plumbing only
    cache = od / "type_prior.npz"
    if cache.exists():
        z = np.load(cache); names, prior, ntrain = z["names"], z["prior"], z["ntrain"]
    else:
        names, prior, ntrain = K.type_prior(train, types)
        np.savez(cache, names=names, prior=prior, ntrain=ntrain)
    print(f"type priors for {len(names)} types in {time.time() - t0:.0f}s (training patients per type {dict(zip(names, ntrain))})", flush=True)
    T = K.load_test_predictions(arms=S2F + [CPGPT, NTV3PRE, "regulatory_raw2492"] + a.extra_arms); grp, labels = K.ctx_x_var(cpg)
    ti = np.searchsorted(names, types[T["sample"]]); ti = np.minimum(ti, len(names) - 1)
    ok = (types[T["sample"]] != "NA") & (names[ti] == types[T["sample"]]) & (ntrain[ti] >= a.min_train)
    T["q"] = prior[ti, T["col"]].astype(np.float64); ok &= np.isfinite(T["q"])
    print(f"entries kept {ok.sum()}/{len(ok)}; test samples kept {len(np.unique(T['si'][ok]))}/{T['nsamp']}", flush=True)
    for k in ("t", "prior", "col", "si", "q"):
        T[k] = T[k][ok]
    T["P"] = {k: v[ok] for k, v in T["P"].items()}; T["grp"] = grp[T["col"]]
    W = K.boot_weights(T["nsamp"], a.boot)
    A, C = report(T, labels, W); A.to_csv(od / "arm_skill.csv", index=False); C.to_csv(od / "gain_split.csv", index=False)
    f = lambda d, cols: d[cols].round(3).to_string(index=False)  # noqa: E731
    al = A[A.group == "all"].set_index("arm")
    c_all = C[C.group == "all"]; c_cell = C[(C.A == "S2F4") & (C.B == CPGPT) & (C.group != "all")]
    (od / "summary.md").write_text(
        "# R18 within-type gain\n\nEntries: labelled test samples with a type of >= %d training patients (%d types); skill against the global prior (skill_g) and "
        "against the per-CpG x tumour-type training mean (skill_q); between_share_of_skill = part of the arm's gain over the global prior from moving along "
        "the type shift of the prior.\n\n```\n" % (a.min_train, int((ntrain >= a.min_train).sum())) + f(al.reset_index(), ["arm", "mse", "skill_g", "skill_q", "slope", "between_share_of_skill"])
        + "\n```\n\nS2F - reference gain, all entries (negative rel_delta_mse = S2F better; gain_mse = per-entry MSE gain = between + within):\n\n```\n"
        + f(c_all, ["A", "B", "rel_delta_mse", "gain_mse", "between_mse", "within_mse", "share_between", "dskill_global", "dskill_type"])
        + "\n```\n\nS2F4 vs CpGPT by island-context x variability cell:\n\n```\n" + f(c_cell, ["group", "rel_delta_mse", "rel_delta_mse_lo", "rel_delta_mse_hi", "share_between", "dskill_global", "dskill_type"])
        + "\n```\n\nCIs for every column are in arm_skill.csv / gain_split.csv.\n")
    print((od / "summary.md").read_text()); print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
