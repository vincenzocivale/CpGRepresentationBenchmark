#!/usr/bin/env python3
"""R58: cross-study summary of the EWAS panel for any set of arms (13 primary tasks): DerSimonian-Laird random-effects meta-analysis with Hartung-Knapp intervals
of the per-task paired AUROC differences (all 13 tasks and one task per publication), Holm over the arm-reference pairs of a design, Friedman / Iman-Davenport test with
Nemenyi post-hoc on the per-task AUROC, and the same meta-analysis for the sensitivity planes. Same statistics as data_bench/derived/ewas_meta_pairs.csv,
ewas_meta_sensitivity.csv, ewas_friedman_ranks.csv, ewas_nemenyi_pairs.csv (the original script, analysis_cross_arm.py, is in no repository): `--check <dir with the 2025 copies>`
rebuilds the 2025 tables from the per-task contrasts of data_bench/derived/ewas_v3_paired_contrasts.csv and asserts they equal the stored ones.
Per-task standard error = (ci_hi - ci_lo) / (2 * 1.959964) of the paired bootstrap interval.
  python scripts/hal/r58_ewas_meta.py --check /tmp/ewas26 ;  python scripts/hal/r58_ewas_meta.py --build   (after the v2 EWAS runs: reads hal outputs, writes outputs/r58_ewas_meta_v1/)
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

Z = stats.norm.ppf(0.975)
ONE_PER_PUB = ["glycemic_t2d", "graves_disease", "ibd_family", "lipid_hdl", "melanoma", "oral_pharyngeal_scc", "psoriasis", "rheumatoid_arthritis"]  # recovered from the stored 2025 table (unique match)


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); out = np.empty(m); out[o] = adj; return out


def meta(x):
    """x: per-task rows (delta_auroc, ci_lo, ci_hi) of one arm-reference pair."""
    d = x.delta_auroc.to_numpy(float); se = ((x.ci_hi - x.ci_lo) / (2 * Z)).to_numpy(float); k = len(d); w = 1 / se ** 2
    mu_fe = (w * d).sum() / w.sum(); Q = (w * (d - mu_fe) ** 2).sum(); C = w.sum() - (w ** 2).sum() / w.sum(); tau2 = max(0.0, (Q - (k - 1)) / C)
    ws = 1 / (se ** 2 + tau2); mu = (ws * d).sum() / ws.sum(); se_dl = ws.sum() ** -0.5
    qh = (ws * (d - mu) ** 2).sum() / (k - 1); se_hk = np.sqrt(qh / ws.sum()); t = stats.t.ppf(0.975, k - 1)
    return dict(n_tasks=k, n_pos=int((d > 0).sum()), mean_delta=d.mean(), dl_mu=mu, dl_ci_lo=mu - Z * se_dl, dl_ci_hi=mu + Z * se_dl, dl_p=2 * stats.norm.sf(abs(mu / se_dl)),
                hk_ci_lo=mu - t * se_hk, hk_ci_hi=mu + t * se_hk, hk_p=2 * stats.t.sf(abs(mu / se_hk), k - 1), tau2=tau2, I2=max(0.0, (Q - (k - 1)) / Q) * 100, Q_p=stats.chi2.sf(Q, k - 1),
                n_ci_pos=int((x.ci_lo > 0).sum()), n_ci_neg=int((x.ci_hi < 0).sum()))


def pairs_table(con, pairs, s2f):
    rows = []
    for design, tasks in (("all_tasks", None), ("one_task_per_publication", ONE_PER_PUB)):
        part = []
        for arm, ref in pairs:
            x = con[(con.arm == arm) & (con.reference == ref)]; x = x if tasks is None else x[x.task.isin(tasks)]
            part.append(dict(arm=arm, reference=ref, design=design, **meta(x)))
        fam = [r for r in part if r["arm"] in s2f and r["reference"] in ("cpgpt_large_locus", "deepcpg_dna_locus")]  # Holm family: the four S2F representations against the two methylation models (measured chromatin and NTv3-pre are descriptive)
        h = dict(zip(map(id, fam), holm([r["hk_p"] for r in fam]))); rows += [dict(r, holm_p_hk=h.get(id(r), np.nan)) for r in part]
    return pd.DataFrame(rows)


def sens_table(con_by_plane, pairs):
    rows = []
    for plane, con in con_by_plane.items():
        part = [dict(plane=plane, arm=a, reference=r, **meta(con[(con.arm == a) & (con.reference == r)])) for a, r in pairs]
        h = holm([r["hk_p"] for r in part]); rows += [dict(r, holm_p_hk=v) for r, v in zip(part, h)]  # Holm over every arm-reference pair of the plane (verified in `check`)
    return pd.DataFrame(rows)


def friedman(auroc, labels):
    """auroc: DataFrame tasks x arms. Returns (ranks table, nemenyi pairs)."""
    N, k = auroc.shape; ranks = auroc.rank(axis=1, ascending=False).mean(); chi2 = stats.friedmanchisquare(*[auroc[c] for c in auroc]).statistic
    F = (N - 1) * chi2 / (N * (k - 1) - chi2); cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    fr = pd.DataFrame(dict(arm=auroc.columns, mean_rank=ranks.to_numpy(), mean_auroc=auroc.mean().to_numpy(), n_tasks=N, friedman_chi2=chi2, friedman_p=stats.chi2.sf(chi2, k - 1),
                           iman_davenport_F=F, iman_davenport_p=stats.f.sf(F, k - 1, (k - 1) * (N - 1)), **{"nemenyi_cd_0.05": cd}))
    nm = [dict(arm_a=a, arm_b=b, rank_diff=ranks[a] - ranks[b], nemenyi_p=stats.studentized_range.sf(np.sqrt(2) * abs(ranks[a] - ranks[b]) / np.sqrt(k * (k + 1) / (12 * N)), k, np.inf), exceeds_cd=bool(abs(ranks[a] - ranks[b]) > cd))
          for a, b in itertools.combinations(auroc.columns, 2)]
    return fr, pd.DataFrame(nm)


S2F25 = ["alphagenome_locus", "enformer_latent_native", "sei_latent_native", "ntv3_post_latent_native"]
PAIRS25 = [(a, r) for a in ("alphagenome_locus", "enformer_latent_native", "sei_latent_native", "ntv3_post_latent_native", "regulatory_raw2492", "ntv3_pre_latent_native") for r in ("cpgpt_large_locus", "deepcpg_dna_locus")]
PAIRS25 = PAIRS25[:2] + [("alphagenome_locus", "ntv3_pre_latent_native")] + PAIRS25[2:]


def plane_con(files):
    """Per-task contrasts of the sensitivity planes: {arm: csv} -> task, arm, reference, delta_auroc, ci_lo, ci_hi (rows `arm - reference`)."""
    rows = []
    for arm, f in files.items():
        for r in pd.read_csv(f).itertuples():
            lhs, rhs = [s.strip() for s in r.contrast.split(" - ")]; rows.append(dict(task=r.task, arm=arm, reference=rhs, delta_auroc=r.delta, ci_lo=r.ci_lo, ci_hi=r.ci_hi))
    return pd.DataFrame(rows)


def flipped(con, arm, ref):
    """The contrast `arm - ref` read as `ref - arm` (sign and interval swapped): the paper reports AlphaGenome - NTv3-pre."""
    x = con[(con.arm == arm) & (con.reference == ref)]
    return pd.DataFrame(dict(task=x.task, arm=ref, reference=arm, delta_auroc=-x.delta_auroc, ci_lo=-x.ci_hi, ci_hi=-x.ci_lo))


def check_sens(d):
    d = Path(d); old = pd.read_csv(d / "ewas_meta_sensitivity.csv"); arms = list(dict.fromkeys(old.arm)); pairs = list(dict.fromkeys(zip(old.arm, old.reference)))
    con = {pl: plane_con({a: d / f"{a}__sens_{pl}_contrasts.csv" for a in arms}) for pl in ("main", "context")}
    new = sens_table(con, pairs); m = old.merge(new, on=["plane", "arm", "reference"], suffixes=("", "_n")); assert len(m) == len(old) == len(new)
    for c in ("n_tasks", "n_pos", "n_ci_pos", "n_ci_neg", "dl_mu", "hk_ci_lo", "hk_ci_hi", "hk_p", "I2", "holm_p_hk"):
        assert np.allclose(m[c], m[c + "_n"], rtol=1e-6, atol=1e-12, equal_nan=True), (c, m[["plane", "arm", "reference", c, c + "_n"]].head(12).to_string())
    print("check ok: ewas_meta_sensitivity reproduced", flush=True)


def check(d):
    d = Path(d); check_sens(d); con = pd.read_csv(d / "ewas_v3_paired_contrasts.csv")
    old = pd.read_csv(d / "ewas_meta_pairs.csv"); flip = flipped(con, "ntv3_pre_latent_native", "alphagenome_locus")
    new = pairs_table(pd.concat([con, flip]), list(zip(old[old.design == "all_tasks"].arm, old[old.design == "all_tasks"].reference)), S2F25)
    m = old.merge(new, on=["arm", "reference", "design"], suffixes=("", "_n")); assert len(m) == len(old)
    for c in ("n_tasks", "n_pos", "mean_delta", "dl_mu", "dl_ci_lo", "dl_ci_hi", "dl_p", "hk_ci_lo", "hk_ci_hi", "hk_p", "tau2", "I2", "Q_p", "holm_p_hk"):
        assert np.allclose(m[c], m[c + "_n"], rtol=1e-6, atol=1e-12, equal_nan=True), (c, m[[c, c + "_n"]].head())
    print("check ok: ewas_meta_pairs reproduced", flush=True)
    of = pd.read_csv(d / "ewas_friedman_ranks.csv").set_index("arm"); au = pd.read_csv(d / "ewas_v3_auroc_8arm.csv").pivot(index="task", columns="arm", values="auroc")[list(of.index)]  # column order = orientation of the pairs
    fr, nm = friedman(au, None); assert np.allclose(of.mean_rank.reindex(fr.arm), fr.mean_rank.to_numpy(), atol=6e-4) and abs(of.friedman_chi2.iloc[0] - fr.friedman_chi2.iloc[0]) < 6e-4
    assert abs(of["nemenyi_cd_0.05"].iloc[0] - fr["nemenyi_cd_0.05"].iloc[0]) < 6e-4 and abs(of.iman_davenport_F.iloc[0] - fr.iman_davenport_F.iloc[0]) < 6e-4
    on = pd.read_csv(d / "ewas_nemenyi_pairs.csv").merge(nm, on=["arm_a", "arm_b"], suffixes=("", "_n")); assert len(on) == len(pd.read_csv(d / "ewas_nemenyi_pairs.csv"))
    assert np.allclose(on.nemenyi_p, on.nemenyi_p_n, rtol=1e-3, atol=1e-9) and (on.exceeds_cd == on.exceeds_cd_n).all() and np.allclose(on.rank_diff, on.rank_diff_n, atol=1e-9)
    print("check ok: Friedman and Nemenyi", flush=True)


O = Path(__file__).resolve().parents[2] / "outputs"
FROZEN = Path(__file__).resolve().parents[2] / "data/registry/ewas_v3_results"
SRC = {"alphagenome_locus": O / "ewas_v3_posthoc_alphagenome", "regulatory_raw2492": O / "ewas_v3_posthoc/regulatory_raw2492",
       **{a: O / "ewas_v3_posthoc_foundation" / a for a in ("enformer_latent_native", "sei_latent_native", "ntv3_pre_latent_native", "ntv3_post_latent_native", "ntv3_v2_pre", "ntv3_v2_post")}}
SENS = {a: O / "ewas_v3_posthoc_sensitivity" / a for a in ("alphagenome_locus", "enformer_latent_native", "ntv3_pre_latent_native", "ntv3_post_latent_native", "regulatory_raw2492", "ntv3_v2_pre", "ntv3_v2_post")}
SWAP = {"ntv3_post_latent_native": "ntv3_v2_post", "ntv3_pre_latent_native": "ntv3_v2_pre"}


def build(gen):
    """Tables of the paper for the arm set `gen`: 2025 (as published), 2026 (NTv3 2026 in place of NTv3 2025) or both releases."""
    sw = lambda l: [SWAP.get(x, x) for x in l] if gen == "2026" else (l + [SWAP[x] for x in l if x in SWAP] if gen == "both" else l)
    order = sw(["alphagenome_locus", "enformer_latent_native", "sei_latent_native", "ntv3_post_latent_native", "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "regulatory_raw2492"])
    if gen == "both":  # display order: each release next to its counterpart
        order = ["alphagenome_locus", "enformer_latent_native", "sei_latent_native", "ntv3_post_latent_native", "ntv3_v2_post", "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "ntv3_v2_pre", "regulatory_raw2492"]
    s2f = [a for a in order if a in S2F25 or a == "ntv3_v2_post"]; arms = [a for a in order if a in SRC]
    con = []
    for a in arms:
        for r in pd.read_csv(SRC[a] / "posthoc_paired_contrasts.csv").itertuples():
            lhs, rhs = [s.strip() for s in r.contrast.split(" - ")]
            if getattr(r, "threshold", "primary") == "primary" and getattr(r, "matching_design", "main") == "main" and r.status == "complete":
                con.append(dict(task=r.task, arm=a, reference=rhs, delta_auroc=r.delta, ci_lo=r.ci_lo, ci_hi=r.ci_hi))
    con = pd.DataFrame(con)
    pairs = [(a, r) for a in s2f + [x for x in order if x in ("regulatory_raw2492",)] for r in ("cpgpt_large_locus", "deepcpg_dna_locus")]
    pre = [x for x in order if x in ("ntv3_pre_latent_native", "ntv3_v2_pre")]
    pairs += [(x, r) for x in pre for r in ("cpgpt_large_locus", "deepcpg_dna_locus")]
    desc = [(ag, x) for x in pre for ag in ["alphagenome_locus"]]
    flips = pd.concat([flipped(con, x, "alphagenome_locus") for x in pre])
    mp = pairs_table(pd.concat([con, flips]), pairs + desc, s2f)
    res = pd.concat([pd.read_csv(SRC[a] / "posthoc_results.csv").assign(arm=a) for a in arms] +
                    [pd.read_csv(FROZEN / "main_results.csv").query("representation in ['cpgpt_large_locus', 'deepcpg_dna_locus']").assign(arm=lambda x: x.representation)])
    res = res[(res.get("threshold", "primary") == "primary") & (res.get("matching_design", "main") == "main")]
    au = res.pivot_table(index="task", columns="arm", values="AUROC")[order]; assert au.shape[0] == 13 and not au.isna().any().any(), au.isna().sum().to_dict()
    fr, nm = friedman(au, None)
    sens_arms = [a for a in arms if a in SENS]; planes = {}
    for pl, name in (("main", "posthoc_paired_contrasts__sensitivity-main.csv"), ("context", "posthoc_paired_contrasts__primary-genomic_context_s1.csv")):
        planes[pl] = plane_con({a: SENS[a] / name for a in sens_arms})
    sp = [(a, r) for a in sens_arms for r in ("cpgpt_large_locus", "deepcpg_dna_locus")]
    return mp, sens_table(planes, sp), fr, nm


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check"); ap.add_argument("--build", choices=["2025", "2026", "both"]); a = ap.parse_args()
    if a.check: check(a.check)
    if a.build:
        out = O / "r58_ewas_meta_v1"; out.mkdir(exist_ok=True); mp, sn, fr, nm = build(a.build)
        for n, d in (("ewas_meta_pairs", mp), ("ewas_meta_sensitivity", sn), ("ewas_friedman_ranks", fr), ("ewas_nemenyi_pairs", nm)): d.to_csv(out / f"{n}_{a.build}.csv", index=False)
        print("wrote", out, a.build)
