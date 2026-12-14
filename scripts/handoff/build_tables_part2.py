#!/usr/bin/env python3
"""T2 handoff, tables part 2: heldout_chromosomes, epic(+by_tissue), external_cohort, controls, chromatin_decoding.
Reads ONLY saved files (data_bench copy of the paper + the CPTAC six-config rescoring from saved deltas). No network is run, no test sample is read.
Usage: build_tables_part2.py <data_bench_dir> <cptac_six_dir> <out_dir>"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

DB, CP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
COLS = ["experiment_id", "model", "checkpoint", "representation", "dataset", "subset", "metric", "value", "ci_lower", "ci_upper", "n_samples", "n_cpgs", "n_seeds", "baseline", "source_file", "script", "commit"]
NAME = {"enformer_latent_native": ("Enformer", "-", "latent (3,072-d)"), "sei_latent_native": ("Sei", "-", "latent (15,360-d)"),
        "alphagenome_locus": ("AlphaGenome", "-", "locus embedding (1,536-d)"), "ntv3_post_latent_native": ("NTv3-post", "2025", "latent (1,536-d)"),
        "ntv3_pre_latent_native": ("NTv3-pre", "2025", "latent (1,536-d)"), "ntv3_v2_post": ("NTv3-post", "2026", "latent (1,024-d)"),
        "ntv3_v2_pre": ("NTv3-pre", "2026", "latent (1,024-d)"), "cpgpt_large_locus": ("CpGPT-large", "-", "DNA encoder (512-d)"), "cpgpt_locus_large": ("CpGPT-large", "-", "DNA encoder (512-d)"),
        "deepcpg_dna_locus": ("DeepCpG-DNA", "-", "DNA module (128-d)"), "caduceus_ph_locus": ("Caduceus-Ph", "-", "locus embedding"),
        "regulatory_raw2492": ("measured chromatin (ENCODE 2,492 peak tracks)", "-", "binary peak tracks"), "composition": ("k-mer composition", "-", "1,370 features")}
def nm(a):
    m = re.match(r"b2_(.*)_pca128$", a)
    if m: n = NAME[m.group(1)]; return n[0], n[1], "PCA-128 of " + n[2]
    if a == "b1_constant": return "constant", "-", "constant vector"
    if a == "b1_lookup": return "per-CpG lookup", "-", "learned per-CpG lookup table (reader-trained)"
    if a == "b2_gauss_d128": return "random Gaussian", "-", "fixed i.i.d. N(0,1), 128-d"
    return NAME[a]
def row(arm, **k):
    m, c, r = nm(arm); d = dict(model=m, checkpoint=c, representation=r); d.update(k); return d
def save(rows, name):
    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df: df[c] = np.nan
    df = df[COLS]; df.to_csv(OUT / name, index=False); print(name, len(df)); return df
rd = lambda p: pd.read_csv(DB / p)

# ------------------------------------------------------------------ heldout chromosomes
rows = []
CFG = {"global": "global_mean", "probe_logit": "predicted_mean", "probe_beta": "predicted_mean_betascale", "oracle": "measured_mean"}
def held(df, split, src, exp, commit, script, cis=False, seedmean=True):
    for (arm, seed), g in df.groupby(["arm", "seed"]):
        g = g[g.mask_fraction == 0.5].set_index("prior")
        if "global" not in g.index: continue
        gmse = g.loc["global", "prior_only_mse"]
        for pr, cn in CFG.items():
            if pr not in g.index: continue
            r = g.loc[pr]; base = dict(experiment_id=exp, dataset="TCGA/TARGET held-out chr20-22 CpGs", n_samples=918, n_cpgs=19800, n_seeds=1, source_file=src, script=script, commit=commit)
            sub = f"{split}; mask 0.50; seed {seed}"
            alone = [("mse", r.prior_only_mse), ("mae", r.prior_only_mae), ("skill_vs_global_mean", 1 - r.prior_only_mse / gmse)]
            for mt, v in alone: rows.append(row(arm, config=None, **{**base, "subset": f"{cn}_alone; {sub}", "metric": mt, "value": v, "baseline": "global_mean_alone"}))
            net = [("mse", r.mse, "mse"), ("mae", r.mae, "mae"), ("skill_vs_global_mean", r.skill_vs_global_prior, "skill_vs_global_prior"), ("per_cpg_r_mac_pcc", r.mac_pcc, "mac_pcc"), ("per_sample_r_mas_pcc", r.mas_pcc, None)]
            for mt, v, ck in net:
                lo = hi = np.nan
                if cis and ck: lo, hi = r[f"{ck}_ci_both_lo"], r[f"{ck}_ci_both_hi"]
                rows.append(row(arm, **{**base, "subset": f"{cn}_network; {sub}", "metric": mt, "value": v, "ci_lower": lo, "ci_upper": hi, "baseline": "global_mean_alone"}))
v25 = rd("unseen_loci/summary_probe_prior.csv"); t25 = rd("unseen_loci_test/summary_test.csv"); v26 = rd("r58/unseen_loci/summary_probe_prior.csv"); t26 = rd("r58/unseen_loci_test/summary_test.csv")
held(v25, "validation", "data_bench/unseen_loci/summary_probe_prior.csv", "EXP-028/030 (R10 probe-prior re-evaluation)", "38d4831", "scripts/hal/r10_probe_prior_eval.py")
held(v26, "validation", "data_bench/r58/unseen_loci/summary_probe_prior.csv", "R58 (r58_unseen_probe_prior.py)", "see hal docs/r58_runbook.md row 27", "scripts/hal/r58_unseen_probe_prior.py")
held(t25, "test", "data_bench/unseen_loci_test/summary_test.csv", "EXP-043 (R42)", "c4b1226", "scripts/hal/r42_test_eval.py", cis=True)
held(t26, "test", "data_bench/r58/unseen_loci_test/summary_test.csv", "EXP-092 (R58 Q18)", "1a47fa9", "scripts/hal/r58_unseen_test_probe.py", cis=True)
# seed means (3-seed arms of 2025): mean of the per-seed values, no CI
H = pd.DataFrame(rows); m = H[H.n_seeds == 1].copy(); m["seed"] = m.subset.str.extract(r"seed (\d+)")[0]; m["rest"] = m.subset.str.replace(r"; seed \d+", "", regex=True)
g = m.groupby(["model", "checkpoint", "representation", "rest", "metric", "experiment_id", "source_file", "script", "commit", "baseline", "dataset", "n_samples", "n_cpgs"], dropna=False)
agg = g.agg(value=("value", "mean"), n_seeds=("seed", "nunique")).reset_index(); agg = agg[agg.n_seeds > 1]; agg["subset"] = agg.rest + "; mean over seeds"; agg["ci_lower"] = agg["ci_upper"] = np.nan
H = pd.concat([H, agg.drop(columns="rest")]); H = H.drop(columns=[c for c in H if c not in COLS]); 
# probe quality (predicted mean alone vs measured training mean of the held-out CpGs)
for f, src in (("unseen_loci/probe_quality.csv", "data_bench/unseen_loci/probe_quality.csv"), ("r58/unseen_loci/probe_quality.csv", "data_bench/r58/unseen_loci/probe_quality.csv")):
    q = rd(f); q = q[q.probe == "probe_logit"]
    for _, r in q.iterrows():
        for mt, v in (("r2_vs_measured_train_mean", r.r2_beta), ("pearson_vs_measured_train_mean", r.pearson_beta), ("mae_vs_measured_train_mean", r.mae_beta)):
            H.loc[len(H)] = dict(zip(COLS, [ "EXP-028/030" if "r58" not in f else "R58", nm(r.arm)[0], nm(r.arm)[1], nm(r.arm)[2], "TCGA/TARGET held-out chr20-22 CpGs", "predicted_mean_alone (ridge probe, logit target); validation; seed 17", mt, v, np.nan, np.nan, np.nan, 19800, 1, "measured_train_patient_mean_of_heldout_cpgs", src, "scripts/hal/r10_probe_prior_eval.py (quality dict)", np.nan]))
save(H.to_dict("records"), "heldout_chromosomes_results.csv")

# ------------------------------------------------------------------ CPTAC six configs
S = pd.read_csv(CP / "cptac_six_configs_per_seed.csv"); Tt = pd.read_csv(CP / "cptac_six_configs_by_tissue_per_seed.csv"); meta = json.load(open(CP / "cptac_six_configs_meta.json"))
cfgn = lambda c: c.replace("predicted", "predicted_mean").replace("measured", "measured_mean").replace("global", "global_mean")
srcs = "hal outputs/paper_r58_cptac_v1/{infer/<arm>/seed_<s>.npz,probe_<arm>.npz} + outputs/paper_r45_cptac_v1/cptac_common.npz (saved deltas re-scored)"
rows = []
def epic_rows(df, seedmean):
    for _, r in df.iterrows():
        arm, cfg, seed = r.arm, cfgn(r.config), r.seed
        sub = f"{cfg}; CPTAC-3 EPIC-only CpGs, eval half (670 samples)" + ("" if seed == "all" else f"; seed {seed}")
        base = dict(experiment_id="EXP-041/050-052/075 (R45/R56/R58 CPTAC)", dataset="CPTAC-3 EPIC-only CpGs", subset=sub, n_samples=int(r.n_samples), n_cpgs=int(r.n_cpgs), n_seeds=1,
                    baseline="global_mean_alone", source_file=srcs, script="scripts/handoff/cptac_six_configs.py (re-scoring of r45_cptac_eval.py / r58_cptac_v2.py outputs)", commit="see README_part2 (handoff worktree)")
        for mt, v, lo, hi in (("mse", r.mse, r.mse_lo, r.mse_hi), ("mae", r.mae, r.mae_lo, r.mae_hi), ("skill_vs_global_mean", r.skill, r.skill_lo, r.skill_hi), ("per_cpg_r_mac_pcc", r.mac_pcc, np.nan, np.nan), ("r_across_cpgs_of_mean", r.r_cpg_mean, np.nan, np.nan)):
            rows.append(row(arm, **{**base, "metric": mt, "value": v, "ci_lower": lo, "ci_upper": hi}))
epic_rows(S, False)
E = pd.DataFrame(rows)
# seed means for arms with > 1 seed (network rows)
m = E[E.subset.str.contains("seed ")].copy(); m["seed"] = m.subset.str.extract(r"seed (\d+)")[0]; m["rest"] = m.subset.str.replace(r"; seed \d+", "", regex=True)
keys = ["model", "checkpoint", "representation", "rest", "metric", "experiment_id", "dataset", "n_samples", "n_cpgs", "baseline", "source_file", "script", "commit"]
a = m.groupby(keys, dropna=False).agg(value=("value", "mean"), ci_lower=("ci_lower", "mean"), ci_upper=("ci_upper", "mean"), n_seeds=("seed", "nunique")).reset_index(); a = a[a.n_seeds > 1]; a["subset"] = a.rest + "; mean over seeds (CI = mean of per-seed CIs)"
E = pd.concat([E, a.drop(columns="rest")]); save(E.to_dict("records"), "epic_results.csv")
rows = []
for _, r in Tt.iterrows():
    base = dict(experiment_id="EXP-041/050-052/075 (R45/R56/R58 CPTAC)", dataset="CPTAC-3 EPIC-only CpGs", subset=f"{cfgn(r.config)}; tissue = {r.tissue}" + ("" if r.seed == "all" else f"; seed {r.seed}"), n_samples=int(r.n_samples),
                n_cpgs=meta["n_targets"], n_seeds=1, baseline="global_mean_alone (same tissue)", source_file=srcs, script="scripts/handoff/cptac_six_configs.py", commit="see README_part2")
    for mt, v in (("mse", r.mse), ("mae", r.mae), ("skill_vs_global_mean", r.skill), ("per_cpg_r_mac_pcc", r.mac_pcc), ("r_across_cpgs_of_mean", r.r_cpg_mean)):
        rows.append(row(r.arm, **{**base, "metric": mt, "value": v}))
E2 = pd.DataFrame(rows); m = E2[E2.subset.str.contains("seed ")].copy(); m["seed"] = m.subset.str.extract(r"seed (\d+)")[0]; m["rest"] = m.subset.str.replace(r"; seed \d+", "", regex=True)
a = m.groupby(keys, dropna=False).agg(value=("value", "mean"), n_seeds=("seed", "nunique")).reset_index(); a = a[a.n_seeds > 1]; a["subset"] = a.rest + "; mean over seeds"
save(pd.concat([E2, a.drop(columns="rest")]).to_dict("records"), "epic_by_tissue_results.csv")

# ------------------------------------------------------------------ GSE90496
rows = []; N, NC = 280, 380987
def ext(arm, regime, subset, nseeds, mse, lo, hi, skill, slo, shi, base, mac=np.nan, src="", exp="", script="", commit="", view="test"):
    b = dict(experiment_id=exp, dataset="GSE90496 (Capper et al. CNS tumours, 450K)", n_samples=N, n_cpgs=NC, n_seeds=nseeds, source_file=src, script=script, commit=commit)
    sub = f"regime {regime}; {view} samples; {subset}"
    rows.append(row(arm, **{**b, "subset": sub, "metric": "mse", "value": mse, "ci_lower": lo, "ci_upper": hi, "baseline": base}))
    rows.append(row(arm, **{**b, "subset": sub, "metric": "skill_vs_regime_prior", "value": skill, "ci_lower": slo, "ci_upper": shi, "baseline": base}))
    if pd.notna(mac): rows.append(row(arm, **{**b, "subset": sub, "metric": "per_cpg_r_mac_pcc", "value": mac, "baseline": base}))
for _, r in rd("gse90496_regimes/summary_regimes.csv").iterrows():
    mac = rd("gse90496_regimes/mac_pcc_regimesAB.csv").set_index(["regime", "arm"]).mac_pcc_mean3.get((r.regime, r.arm), np.nan)
    base = "TCGA per-CpG training mean (regime A prior)" if r.regime == "A" else "CNS per-CpG training mean (regime B prior)"
    ext(r.arm, r.regime, "mean over seeds 17/42/97", 3, r.mse, r.mse_ci_lo, r.mse_ci_hi, r.skill_own_prior, r.skill_own_ci_lo, r.skill_own_ci_hi, base, mac, "data_bench/gse90496_regimes/summary_regimes.csv", "EXP-036 (R39)", "scripts/hal/gse90496_regimes.py analyze", "f137918")
for _, r in rd("gse90496_regimes/summary_regimeC.csv").iterrows():
    ext(r.arm, "C", "seed 17", 1, r.mse, r.mse_ci_lo, r.mse_ci_hi, r.skill, r.skill_ci_lo, r.skill_ci_hi, "CNS per-CpG training mean (regime C prior)", r.mac_pcc, "data_bench/gse90496_regimes/summary_regimeC.csv", "EXP-036 (R39 regime C)", "scripts/hal/gse90496_regimes.py analyze-c", "f137918")
for _, r in rd("gse90496/summary.csv").query("setting=='retrained_val_seed17'").iterrows():
    ext(r.arm, "C", "seed 17 (CNS-retrained reader, VALIDATION samples; selection, not a test read)", 1, r.mse, r.mse_ci_lo, r.mse_ci_hi, r.skill, r.skill_ci_lo, r.skill_ci_hi, "CNS per-CpG training mean", np.nan, "data_bench/gse90496/summary.csv", "EXP-001 (R7)", "scripts/hal/gse90496_contrasts.py", "a3c49de", view="validation")
for _, r in rd("r58/gse90496_regimes/summary.csv").iterrows():
    base = {"A": "TCGA per-CpG training mean", "B": "CNS per-CpG training mean", "C": "CNS per-CpG training mean"}[r.regime]
    ext(r.arm, r.regime, "seed 17 (all arms re-listed at seed 17)", 1, r.mse, r.mse_ci_lo, r.mse_ci_hi, r.skill, r.skill_ci_lo, r.skill_ci_hi, base, r.mac_pcc, "data_bench/r58/gse90496_regimes/summary.csv", "EXP-089/090/091 (R58 Q15-17)", "scripts/hal/r58_gse90496_v2.py", "1a47fa9")
pa = json.load(open(DB / "gse90496_regimes/priors_alone.json"))
for nme, key, regs in (("TCGA per-CpG training mean (regime A prior)", "mse_tcga_prior", "A"), ("CNS per-CpG training mean (regimes B, C prior)", "mse_cns_prior", "B/C")):
    rows.append(dict(model="prior alone", checkpoint="-", representation=nme, experiment_id="EXP-036 (R39)", dataset="GSE90496 (Capper et al. CNS tumours, 450K)", subset=f"regime {regs} prior used alone; test samples", metric="mse", value=pa[key], n_samples=N, n_cpgs=NC, n_seeds=1,
                     source_file="data_bench/gse90496_regimes/priors_alone.json", script="scripts/hal/gse90496_regimes.py", commit="f137918"))
def contr(df, src, exp, script, commit, regcol=None, seedmean=False):
    for _, r in df.iterrows():
        if seedmean and str(r.seed) != "mean" and regcol != "setting": continue
        reg = r[regcol] if regcol and regcol in r else r.get("regime")
        reg = "C" if reg == "regimeC" else reg
        sub = f"regime {reg}; test samples; " + ("mean over seeds 17/42/97" if str(r.get("seed")) == "mean" else f"seed {r.get('seed', 17)}") + f"; paired contrast {r.arm} vs {r.reference}"
        rows.append(row(r.arm, experiment_id=exp, dataset="GSE90496 (Capper et al. CNS tumours, 450K)", subset=sub, metric="relative_delta_mse (negative = arm better)", value=r.rel_delta_mse,
                        ci_lower=r.get("rel_delta_mse_ci_lo", r.get("rel_ci_lo")), ci_upper=r.get("rel_delta_mse_ci_hi", r.get("rel_ci_hi")), n_samples=N, n_cpgs=NC, n_seeds=3 if str(r.get("seed")) == "mean" else 1, baseline=r.reference, source_file=src, script=script, commit=commit))
contr(rd("gse90496_regimes/contrasts_regimes.csv"), "data_bench/gse90496_regimes/contrasts_regimes.csv", "EXP-036", "scripts/hal/gse90496_regimes.py analyze", "f137918", seedmean=True)
contr(rd("gse90496_regimes/contrasts_regimeC.csv"), "data_bench/gse90496_regimes/contrasts_regimeC.csv", "EXP-036", "scripts/hal/gse90496_regimes.py analyze-c", "f137918", regcol="setting")
contr(rd("r58/gse90496_regimes/contrasts.csv"), "data_bench/r58/gse90496_regimes/contrasts.csv", "EXP-091 (R58 Q17)", "scripts/hal/r58_gse90496_v2.py", "1a47fa9")
save(rows, "external_cohort_results.csv")

# ------------------------------------------------------------------ controls
rows = []; B = dict(dataset="TCGA/TARGET masking benchmark (mask 0.50)", n_cpgs=408399)
c25, c26 = rd("controls/controls_skill.csv"), rd("r58/controls/controls_skill.csv")
com = c25.merge(c26, on="arm"); assert np.allclose(com.skill_x, com.skill_y) and np.allclose(com.ci_lo_x, com.ci_lo_y), "2025 rows of the 2026 file differ"
c = pd.concat([c25.assign(src="data_bench/controls/controls_skill.csv"), c26[~c26.arm.isin(c25.arm)].assign(src="data_bench/r58/controls/controls_skill.csv")])
for _, r in c.iterrows():
    rows.append(row(r.arm, **B, experiment_id="B1/B2 controls (EXP-003 test; controls_bootstrap.py validation); R58 Q7/Q8/Q19 for 2026", subset="validation; seed 17; mask 0.50 (n_pairs 940,032; 2,687 blocks; 2,000 replicates)", metric="skill_vs_global_prior", value=r.skill, ci_lower=r.ci_lo, ci_upper=r.ci_hi,
                    n_samples=int(r.n_patients), n_seeds=1, baseline="per-CpG training mean (prior)", source_file=r.src, script="scripts/controls_bootstrap.py [--v2]", commit="n/a (see EXP-003; EXP-078/079/085)"))
fv = rd("controls/frozen_validation_summary.csv"); fv = fv[fv.group == "frozen"]
for _, r in fv.iterrows():
    for mt, v in (("mse", r.mse_mean), ("mae", r.mae_mean), ("skill_vs_global_prior", r.skill_mean)):
        rows.append(row(r.arm, **B, experiment_id="frozen validation summary (3 seeds)", subset="validation; native arm; mean over seeds; seed SD in source", metric=mt, value=v, n_samples=918, n_seeds=int(r.n_seeds), baseline="per-CpG training mean (prior)", source_file="data_bench/controls/frozen_validation_summary.csv", script="scripts/summarize_runs.py", commit="n/a"))
for f, exp in (("controls/test_summaries.json", "EXP-003 (R15)"), ("r58/controls/test_summaries.json", "EXP-093/094 (R58 Q22/Q23)")):
    for x in json.load(open(DB / f)):
        arm = re.search(r"tcga_array_genomewide/([^/]+)/native_frozen", x["path"]).group(1); s = x["summary"]["evaluation"]["seen"]["mask_0.50"]
        for mt, v in (("mse", s["mse"]), ("mae", s["mae"]), ("skill_vs_global_prior", s["skill_vs_prior"]), ("per_cpg_r_mac_pcc", s["mac_pcc"]), ("per_sample_r_mas_pcc", s["mas_pcc"])):
            rows.append(row(arm, **B, experiment_id=exp, subset="TEST; seed 17; seen loci; mask 0.50 (no CI: one run)", metric=mt, value=v, n_samples=918, n_seeds=1, baseline="per-CpG training mean (prior)", source_file=f"data_bench/{f}", script="scripts/hal/controls_test_eval.py / r58_controls_test_eval.py", commit="n/a"))
t = rd("recon_test/table1_seed_sd.csv"); t = t[t["mask"] == 0.5]
for _, r in t.iterrows():
    for mt, v, sd in (("mse", r.mse_mean, r.mse_sd), ("mae", r.mae_mean, r.mae_sd), ("skill_vs_global_prior", r.skill_vs_prior_mean, r.skill_vs_prior_sd), ("per_cpg_r_mac_pcc", r.mac_pcc_mean, r.mac_pcc_sd)):
        rows.append(row(r.arm, **B, experiment_id="Table 1 native arms (test)", subset=f"TEST; native arm; mean over seeds; seed SD={sd:.6g}", metric=mt, value=v, n_samples=918, n_seeds=int(r.n_seeds), baseline="per-CpG training mean (prior)", source_file="data_bench/recon_test/table1_seed_sd.csv", script="scripts/make_table1_seed_sd.py", commit="n/a"))
for _, r in rd("r55/test_summary_mask050_test_ntv3v2.csv").iterrows():
    for mt, v in (("mse", r.mse_mean), ("mae", r.mae_mean), ("skill_vs_global_prior", r.skill_vs_prior_mean), ("per_cpg_r_mac_pcc", r.mac_pcc_mean)):
        rows.append(row(r.arm, **B, experiment_id="EXP-071 (R55 test read)", subset="TEST; native arm; seed 17", metric=mt, value=v, n_samples=918, n_seeds=1, baseline="per-CpG training mean (prior)", source_file="data_bench/r55/test_summary_mask050_test_ntv3v2.csv", script="scripts/hal/ntv3v2_test_eval.py", commit="211dfeb"))
for f, src in (("controls/controls_contrasts.csv", "data_bench/controls/controls_contrasts.csv"), ("r58/controls/controls_contrasts.csv", "data_bench/r58/controls/controls_contrasts.csv")):
    for _, r in rd(f).iterrows():
        if f.startswith("r58") and not (("v2" in r.arm) or ("v2" in r.reference)): continue
        rows.append(row(r.arm, **B, experiment_id="controls paired contrast", subset=f"validation; seed 17; family {r.family}; Holm p={r.holm_p:.4g}", metric="delta_skill_vs_reference", value=r.delta_skill, ci_lower=r.ci_lo, ci_upper=r.ci_hi, n_samples=918, n_seeds=1, baseline=r.reference, source_file=src, script="scripts/controls_bootstrap.py", commit="n/a"))
save(rows, "controls_results.csv")

# ------------------------------------------------------------------ chromatin decoding
rows = []
for f, exp in (("chromatin_decoding/results.csv", "EXP-006 (R26 step 1)"), ("caduceus/r26__results.csv", "R34 (Caduceus, r34/r26)"), ("r55/chromatin_decoding_results.csv", "EXP-071 (R55 r26)")):
    for _, r in rd(f).iterrows():
        for mt, v, lo, hi in (("mean_auroc_over_tracks_chrom_mean", r.mean_auroc_chrom, r.ci_lo, r.ci_hi), ("mean_auroc_over_tracks_pooled", r.mean_auroc_pooled, np.nan, np.nan)):
            rows.append(row(r.arm, experiment_id=exp, dataset="ENCODE peak-overlap tracks (binary) at the benchmark CpGs", subset=f"track_family={r.track_family}; n_tracks={int(r.n_tracks)}; 5-fold chromosome-held-out ridge (PCA-512); CI = 22-chromosome bootstrap",
                            metric=mt, value=v, ci_lower=lo, ci_upper=hi, n_cpgs=408399, n_seeds=1, baseline="AUROC 0.5", source_file=f"data_bench/{f}", script="scripts/hal/r26_chromatin_decodability.py", commit="592d935" if "caduceus" not in f and "r55" not in f else "see EXP"))
save(rows, "chromatin_decoding_results.csv")
