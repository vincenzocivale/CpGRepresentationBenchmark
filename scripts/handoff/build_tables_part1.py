"""T2 writer handoff, tables part 1. Reads only saved outputs (data_bench copy + scratch copies of hal metrics files); writes new CSVs, no result is recomputed
except seed means of per-seed test metrics (mean over the saved per-seed rows) and counts.
Usage: python build_tables_part1.py <data_bench> <scratch_dir_with_hal_copies> <out_dir>
"""
import sys, json
import numpy as np, pandas as pd
from pathlib import Path

DB, SC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
COMMIT = "c67c77f"  # hal benchmark repo HEAD when the tables were built (2026-12-14); producing commits of older files are not recorded in the files
SCHEMA = ["experiment_id", "model", "checkpoint", "representation", "dataset", "subset", "metric", "value", "ci_lower", "ci_upper",
          "n_samples", "n_cpgs", "n_seeds", "baseline", "source_file", "script", "commit"]
# arm id -> (model display, checkpoint, family)
ARM = {
    "enformer_latent_native": ("Enformer", "", "S2F"), "sei_latent_native": ("Sei", "", "S2F"), "alphagenome_locus": ("AlphaGenome", "", "S2F"),
    "ntv3_post_latent_native": ("NTv3", "post-2025", "S2F"), "ntv3_v2_post": ("NTv3", "post-2026", "S2F"),
    "ntv3_pre_latent_native": ("NTv3", "pre-2025", "gLM"), "ntv3_v2_pre": ("NTv3", "pre-2026", "gLM"), "caduceus_ph_locus": ("Caduceus-Ph", "", "gLM"),
    "cpgpt_large_locus": ("CpGPT-large", "", "methylation FM"), "deepcpg_dna_locus": ("DeepCpG-DNA", "", "methylation FM"),
    "regulatory_raw2492": ("measured chromatin (ENCODE 2,492 tracks)", "", "reference"), "regulatory_histone_dnase_v1": ("histone+DNase SVD256 (secondary)", "", "reference"),
    "composition": ("sequence composition", "", "reference"), "kmer_composition": ("k-mer composition network (1,370 d)", "", "reference"),
    "trees": ("boosted trees on composition", "", "reference"),
}


def mk(exp, arm, dataset, subset, metric, value, lo=None, hi=None, ns=None, nc=None, nseed=None, base="", src="", script="", rep=None):
    m, ck, fam = ARM.get(arm, (arm, "", ""))
    return dict(experiment_id=exp, model=m, checkpoint=ck, representation=rep or arm, dataset=dataset, subset=subset, metric=metric, value=value,
                ci_lower=lo, ci_upper=hi, n_samples=ns, n_cpgs=nc, n_seeds=nseed, baseline=base, source_file=src, script=script, commit=COMMIT)


def save(rows, name):
    d = pd.DataFrame(rows)[SCHEMA]
    d.to_csv(OUT / name, index=False)
    print(name, len(d))
    return d


def rd(p):
    return pd.read_csv(DB / p)


# ------------------------------------------------------------------ levels_results.csv
rows = []
TG = {"mean_beta": "mean beta (train-patient mean)", "sd_beta": "variability (train-patient SD)", "rt": "replication timing"}


def levels(df, src, ref, script, exp, arms=None):
    for r in df.itertuples():
        if r.target not in TG or r.metric != "r2" or (arms and r.arm not in arms):
            continue
        base = {"embedding": "none (embedding alone, PCA-512 inside folds if >512 d)", "residual": f"embedding residualised on composition ({ref})",
                "emb+comp": f"embedding + composition ({ref}) design", "composition": f"composition alone ({ref}), PCA-512 inside folds if c1370"}[r.variant]
        rows.append(mk(exp, r.arm, "TCGA+TARGET 405,786 CpG sites, chromosome-held-out ridge probe", f"target={TG[r.target]}; variant={r.variant}", f"R2 ({r.variant})",
                       r.value, r.ci_lo, r.ci_hi, None, r.n, 1, base, src, script, rep=f"{r.arm}" if r.variant != "composition" else f"composition_{ref}"))


old = rd("beyond_composition/results.csv"); c13 = rd("r59_r67/c1370/beyond_composition_results.csv"); r55 = rd("r55/beyond_composition_results.csv")
cad = rd("r59_r67/c1370/caduceus__r25_results.csv"); cad_old = rd("caduceus/r25__results.csv")
# integrity: embedding rows of the 2025 arms are identical in the k4 and c1370 runs; 2026 rows of r55 vs nothing to compare
a = old[(old.variant == "embedding")].set_index(["arm", "target"]).value; b = c13[(c13.variant == "embedding")].set_index(["arm", "target"]).value
assert (a - b.reindex(a.index)).abs().max() < 1e-12, "embedding rows differ between k4 and c1370 folders"
levels(c13[c13.arm != "composition"], "data_bench/r59_r67/c1370/beyond_composition_results.csv (hal outputs/paper_state_info_v1/r25_c1370/results.csv)", "c1370", "scripts/hal/r25_beyond_composition.py (COMP_FEATURES=c1370)", "R25/R57")
levels(c13[c13.arm == "composition"], "data_bench/r59_r67/c1370/beyond_composition_results.csv", "c1370", "scripts/hal/r25_beyond_composition.py (COMP_FEATURES=c1370)", "R25/R57")
levels(r55[r55.arm.str.startswith("ntv3_v2")], "data_bench/r55/beyond_composition_results.csv (hal outputs/paper_state_info_v1/r55/r25_c1370)", "c1370", "scripts/hal/r25_beyond_composition.py (COMP_FEATURES=c1370, NTv3 2026 arms)", "R55")
levels(cad[cad.arm != "composition"], "data_bench/r59_r67/c1370/caduceus__r25_results.csv", "c1370", "scripts/hal/r25_beyond_composition.py (COMP_FEATURES=c1370)", "R34/R57")
# k4 reference (superseded): composition row and residual / emb+comp rows of the first runs
levels(old[old.variant == "composition"], "data_bench/beyond_composition/results.csv (hal r25/results.csv, SUPERSEDED k<=4 composition, 346 features)", "k4", "scripts/hal/r25_beyond_composition.py (COMP_FEATURES=k4)", "R25 (superseded)")
levels(old[old.variant.isin(["residual", "emb+comp"])], "data_bench/beyond_composition/results.csv (SUPERSEDED k4 reference)", "k4", "scripts/hal/r25_beyond_composition.py (COMP_FEATURES=k4)", "R25 (superseded)")
# trees reference (R31; 1,370 features, HistGradientBoosting)
tr = rd("r58/trees/results.csv")
for r in tr[(tr.arm == "trees") & tr.target.isin(TG)].itertuples():
    rows.append(mk("R31", "trees", "TCGA+TARGET 405,786 CpG sites, chromosome-held-out", f"target={TG[r.target]}; variant={r.variant}", f"R2 ({r.variant})", r.value, r.ci_lo, r.ci_hi, None, r.n, 1,
                   "none", "data_bench/r58/trees/results.csv", "scripts/hal/r31_nonlinear_sequence_baseline.py --kmax 5"))
lev = save(rows, "levels_results.csv")

# ------------------------------------------------------------------ matched_pairs_results.csv
rows = []
mp = rd("matched_pairs/matched_pairs.csv")
for r in mp.itertuples():
    rows.append(mk("R27", r.arm, "TCGA train-patient SD: high vs low variability CpG pairs matched on composition", "R27 original pairs (composition k4 matching features; see matched_pairs README)", "pair AUROC", r.pair_auroc, r.ci_lo, r.ci_hi, None, None, 1, "0.5 = chance",
                   "data_bench/matched_pairs/matched_pairs.csv", "scripts/hal/r27_same_sequence_different_state.py", rep=r.arm).copy() | dict(n_cpgs=r.n_pairs))
for r in mp.itertuples():
    rows.append(mk("R27", r.arm, "same pairs, unmatched tertiles", "R27 unmatched high-vs-low tertiles", "pair AUROC", r.auroc_unmatched_tertiles, r.un_ci_lo, r.un_ci_hi, None, None, 1, "0.5 = chance",
                   "data_bench/matched_pairs/matched_pairs.csv", "scripts/hal/r27_same_sequence_different_state.py") | dict(n_cpgs=r.n_pairs))
for r in rd("r55/matched_pairs.csv").itertuples():
    rows.append(mk("R55", r.arm, "R27 pairs (43,787)", "R27 original pairs; composition probe c1370", "pair AUROC", r.pair_auroc, r.ci_lo, r.ci_hi, None, None, 1, "0.5 = chance",
                   "data_bench/r55/matched_pairs.csv", "scripts/hal/r27_same_sequence_different_state.py (COMP_FEATURES=c1370)") | dict(n_cpgs=r.n_pairs))
cp = rd("r59_r67/r59/pair_auroc.csv")
for r in cp.itertuples():
    rows.append(mk("R59", r.arm, "R59 pairs matched on composition AND mean beta", f"caliper |delta mean|<={r.caliper}; pairs={r.n_pairs}", "pair AUROC", r.pair_auroc, r.ci_lo, r.ci_hi, None, None, 1, "0.5 = chance",
                   "data_bench/r59_r67/r59/pair_auroc.csv", "scripts/hal/r59*.py on branch mission/fig2-r59-r61 (worktree CpGRepresentationBenchmark-fig2)") | dict(n_cpgs=r.n_pairs))
    if r.arm not in ("composition", "mean_only_mu(1-mu)", "mean_only_baseline"):
        rows.append(mk("R59", r.arm, "R59 pairs matched on composition AND mean beta", f"difference vs composition; caliper {r.caliper}", "pair AUROC minus composition", r.diff_vs_composition, r.diff_ci_lo, r.diff_ci_hi, None, None, 1, "composition",
                       "data_bench/r59_r67/r59/pair_auroc.csv", "scripts/hal/r59*.py") | dict(n_cpgs=r.n_pairs))
bal = rd("r59_r67/r59/balance.csv")
for r in bal.itertuples():
    rows.append(mk("R59", "balance", "R59/R27 pair balance", r.metric, "balance statistic", r.value, src="data_bench/r59_r67/r59/balance.csv", script="scripts/hal/r59*.py", base="", rep="pair set"))
for r in rd("r59_r67/r61/pair_differences_caduceus_summary.csv").itertuples():
    rows.append(mk("R61", r.arm, "R27 pairs (43,787)", "share of pairs with positive predicted SD difference", "pair AUROC", r.pair_auroc, None, None, None, r.n, 1, "0.5 = chance",
                   "data_bench/r59_r67/r61/pair_differences_caduceus_summary.csv", "scripts/hal/r27_pair_differences.py (Caduceus)"))
for src, exp, tag in (("r50/stringency.csv", "R50 (SUPERSEDED, k4 composition)", "k4"), ("r58/r50/stringency.csv", "R50/R58 (c1370)", "c1370")):
    for r in rd(src).itertuples():
        rows.append(mk(exp, r.arm, "R27 pairs, closest fraction by matching distance", f"closest {int(r.frac * 100)}% of pairs; composition {tag}", "pair AUROC", r.pair_auroc, r.ci_lo, r.ci_hi, None, None, 1, "0.5 = chance",
                       "data_bench/" + src, "scripts/hal/r50_matching_stringency.py") | dict(n_cpgs=r.n_pairs))
        if r.arm != "composition":
            rows.append(mk(exp, r.arm, "R27 pairs, closest fraction by matching distance", f"closest {int(r.frac * 100)}% of pairs; composition {tag}", "pair AUROC minus composition", r.minus_composition, r.mc_lo, r.mc_hi, None, None, 1, "composition",
                           "data_bench/" + src, "scripts/hal/r50_matching_stringency.py") | dict(n_cpgs=r.n_pairs))
mpd = save(rows, "matched_pairs_results.csv")
# n_cpgs column holds the number of PAIRS in this file (documented in README)

# ------------------------------------------------------------------ individual_prediction_results.csv + prediction_by_masking.csv
per_seed = []
for f, tag in (("test_confirmation_v2_analysis_metrics_all_masks_test.csv", None), ("paper_ntv3v2_test_v1_metrics_all_masks_test.csv", "v2"), ("paper_caduceus_test_v1_metrics_all_masks_test.csv", "cad")):
    d = pd.read_csv(SC / f); d["file"] = f; per_seed.append(d)
P = pd.concat(per_seed)
# the three files must agree on every shared (arm, seed, mask)
chk = P.groupby(["arm", "seed", "mask"]).skill_vs_prior.agg(lambda s: s.max() - s.min()).max()
assert chk < 1e-12, f"metrics files disagree: {chk}"
P = P.drop_duplicates(["arm", "seed", "mask"]).copy()
km = pd.read_csv(SC / "paper_kmer_test_v1_table1_row_kmer.csv"); km["seed"] = 17
P = pd.concat([P, km.rename(columns={})], ignore_index=True)
P["file"] = P.get("file").fillna("paper_kmer_test_v1/table1_row_kmer.csv")
SRC = {"paper_kmer_test_v1/table1_row_kmer.csv": "hal outputs/paper_kmer_test_v1/table1_row_kmer.csv"}
MET = ["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]
MN = {"mse": "MSE", "mae": "MAE", "mas_pcc": "per-sample correlation (mas_pcc)", "mac_pcc": "per-CpG correlation across samples (mac_pcc)", "skill_vs_prior": "skill vs per-CpG train mean"}


def srcof(arm):
    if arm == "kmer_composition":
        return "hal outputs/paper_kmer_test_v1/table1_row_kmer.csv"
    if arm == "caduceus_ph_locus":
        return "hal outputs/paper_caduceus_test_v1/metrics_all_masks_test.csv"
    return "hal outputs/paper_ntv3v2_test_v1/metrics_all_masks_test.csv (2025 arms identical in outputs/test_confirmation_v2/analysis/metrics_all_masks_test.csv)"


rows_i, rows_m = [], []
for (arm, mask), g in P.groupby(["arm", "mask"]):
    for seed, gs in [(int(s), x) for s, x in g.groupby("seed")] + [("mean", g)]:
        for m in MET:
            v = float(gs[m].mean()); n_s = len(gs)
            row = mk("masking reader TEST", arm, "TCGA+TARGET test, 918 samples, masked-entry reconstruction", f"mask={mask}; seed={seed}", MN[m], v, None, None, 918, 408399, n_s if seed == "mean" else 1,
                     "per-CpG training mean (prior)", srcof(arm), "scripts/run_masking_benchmark.py + hal/ntv3v2_test_eval.py, kmer_test_eval.py, caduceus_test_eval.py (test read once, gated)")
            row["n_samples"] = 918
            rows_m.append(row)
            if abs(mask - 0.5) < 1e-9:
                rows_i.append(row)
# seed SD and seed range (published table1_seed_sd) for the multi-seed arms
for f in ("recon_test/table1_seed_sd.csv", "recon_test/table1_seed_sd_caduceus.csv"):
    t = rd(f)
    for r in t[t["mask"] == 0.5].itertuples():
        for m in ("mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"):
            for suffix, lab in (("sd", "seed SD (n-1)"),):
                col = f"{m}_{suffix}"
                if hasattr(r, col):
                    mean_col = f"{m}_mean"
                    rows_i.append(mk("masking reader TEST", r.arm, "TCGA+TARGET test, 918 samples", "mask=0.5; across seeds", f"{MN[m]}: {lab}", getattr(r, col), None, None, 918, 408399, int(r.n_seeds),
                                     "per-CpG training mean (prior)", "data_bench/" + f, "scripts/make_table1_seed_sd.py"))
# seed-17 network CI (joint sample x 1-Mb block bootstrap, 2,000 draws)
for r in rd("r59_r67/r66/r66_skill_ci.csv").itertuples():
    rows_i.append(mk("R66", r.arm, "TCGA+TARGET test, 918 samples", f"mask=0.5; {r.seed_basis}; published basis: {r.published_basis}", "skill vs per-CpG train mean (CI of the seed-17 network)", r.value, r.ci_lo, r.ci_hi, r.n_patients, 408399, 1,
                     "per-CpG training mean (prior)", "data_bench/r59_r67/r66/r66_skill_ci.csv", "r66 script on mission/fig2-r59-r61 (EXP-108)"))
save(rows_i, "individual_prediction_results.csv")
save(rows_m, "prediction_by_masking.csv")

# ------------------------------------------------------------------ prediction_by_variability.csv (R68)
rows = []
for r in rd("r59_r67/r68/r68_skill_by_variability.csv").itertuples():
    rows.append(mk("R68 (EXP-120)", r.arm, "TCGA+TARGET test, 918 samples, mask 0.50", f"variability decile {r.bin} (train SD {r.sd_lo:.4f}-{r.sd_hi:.4f}); n_entries={r.n_entries}", "skill vs per-CpG train mean", r.skill, r.ci_lo, r.ci_hi, 918, None, r.n_seeds,
                   "per-CpG training mean (prior)", "data_bench/r59_r67/r68/r68_skill_by_variability.csv", "r68 script on mission/fig2-r59-r61 (EXP-120)"))
save(rows, "prediction_by_variability.csv")

# ------------------------------------------------------------------ prediction_by_tumour_type.csv
rows = []
skipc = {"cancer", "n", "delta_S2F_CpGPT", "delta_lo", "delta_hi"}
for f, exp in (("derived/error_by_cancer_type.csv", "per-type skill (2025 arms, 3-seed mean; k-mer 1 seed)"), ("derived/error_by_cancer_type_ntv3v2026.csv", "per-type skill (2026 arms seed 17; 2025 S2F arms 3-seed mean)")):
    t = rd(f)
    name2arm = {v[0] + ("-" + v[1] if v[1] else ""): k for k, v in ARM.items()}
    for r in t.to_dict("records"):
        for c, v in r.items():
            if c in skipc or pd.isna(v):
                continue
            arm = {"NTv3-post": "ntv3_post_latent_native", "NTv3-pre": "ntv3_pre_latent_native", "NTv3-post-2026": "ntv3_v2_post", "NTv3-pre-2026": "ntv3_v2_pre", "ENCODE chromatin": "regulatory_raw2492",
                   "CpGPT": "cpgpt_large_locus", "DeepCpG": "deepcpg_dna_locus", "Caduceus": "caduceus_ph_locus", "k-mer composition": "kmer_composition", "Enformer": "enformer_latent_native",
                   "Sei": "sei_latent_native", "AlphaGenome": "alphagenome_locus"}[c]
            rows.append(mk(exp, arm, "TCGA test samples of one tumour type (types with >=1 test sample; CI only for larger types)", f"type={r['cancer']}", "skill vs per-CpG train mean", v, None, None, int(r["n"]), None,
                           1 if arm in ("kmer_composition", "ntv3_v2_post", "ntv3_v2_pre") else 3, "per-CpG training mean (prior)", "data_bench/" + f, "scripts/make_tables.py (derives from error_anatomy/per_sample.csv)"))
        if not pd.isna(r.get("delta_S2F_CpGPT")):
            g = "mean of the 4 S2F arms (2025: Enformer, Sei, AlphaGenome, NTv3-post)" if "2026" not in f else "mean of the 4 S2F arms (Enformer, Sei, AlphaGenome, NTv3-post-2026)"
            rows.append(mk(exp, "S2F group", "TCGA test samples of one tumour type", f"type={r['cancer']}; {g} minus CpGPT", "skill difference", r["delta_S2F_CpGPT"], r.get("delta_lo"), r.get("delta_hi"), int(r["n"]), None, None,
                           "CpGPT-large", "data_bench/" + f, "scripts/make_tables.py"))
save(rows, "prediction_by_tumour_type.csv")
