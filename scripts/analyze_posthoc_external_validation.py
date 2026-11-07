#!/usr/bin/env python3
"""VALIDATION-only analysis of the post-hoc GSE40279 arms (Enformer, Sei, NTv3-pre, NTv3-post, raw2492) next to the frozen/post-hoc
arms (CpGPT-large, DeepCpG-DNA, AlphaGenome). Never reads test. Per arm x seed x fraction metrics; paired bootstrap
(patients x 1Mb blocks, 2000 reps, seed 17, repo implementation) of delta MSE = arm - regulatory_raw2492 at mask 0.50, per seed.
Output: outputs/external_reconstruction_posthoc_foundation/analysis_validation/{metrics.csv,delta_vs_raw2492.csv,summary.md}"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark.encode_atlas.statistics import prediction_table, paired_bootstrap
from cpg_repr_benchmark.data.methylation import read_axis
FR = ["0.15", "0.30", "0.50", "0.70", "0.90"]; REPS = 2000
EXT = "outputs/external_reconstruction_v1/benchmark/masking/external_gse40279_v1"
NEW = "outputs/external_reconstruction_posthoc_foundation/benchmark/masking/external_gse40279_v1"
AG = "outputs/external_reconstruction_posthoc_alphagenome/benchmark/masking/external_gse40279_v1"
ARMS = {"regulatory_raw2492": NEW, "enformer_latent_native": NEW, "sei_latent_native": NEW, "ntv3_pre_latent_native": NEW,
        "ntv3_post_latent_native": NEW, "alphagenome_locus": AG, "cpgpt_large_locus": EXT, "deepcpg_dna_locus": EXT}
REF = "regulatory_raw2492"
man = json.loads((ROOT / "configs/external/gse40279_v1_freeze_manifest.json").read_text())
ids, names = read_axis(ROOT / man["files"]["dataset_h5"])
reg = pd.read_parquet(ROOT / "data/cpg/registries/array_cpg_map.parquet", columns=["cpg_idx", "chr", "pos"]).set_index("cpg_idx").reindex(ids).reset_index()
def rundir(arm, seed):
    r = glob.glob(str(ROOT / ARMS[arm] / arm / f"native_frozen/seed_{seed}/*"))
    assert len(r) == 1, (arm, seed, r); return Path(r[0])
rows, tabs, drows = [], {}, []
for seed in (17, 42, 97):
    for arm in ARMS:
        d = rundir(arm, seed); assert not (d / "evaluation/test").exists() or arm in ("alphagenome_locus", "cpgpt_large_locus", "deepcpg_dna_locus")
        s = json.loads((d / "evaluation/validation/summary.json").read_text())["evaluation"]["seen"]
        for f in FR:
            m = s[f"mask_{f}"]; rows.append({"arm": arm, "seed": seed, "fraction": float(f), **{k: m[k] for k in ("mse", "mae", "mas_pcc", "mac_pcc", "prior_mse", "skill_vs_prior")}})
        with np.load(d / "evaluation/validation/seen/mask_0.50/predictions.npz") as z:
            tabs[(arm, seed)] = prediction_table({k: z[k] for k in z}, reg, names)
    for arm in ARMS:
        if arm == REF: continue
        b = paired_bootstrap(tabs[(REF, seed)], tabs[(arm, seed)], seed=17, replicates=REPS)
        drows.append({"arm": arm, "seed": seed, "delta_mse_vs_raw2492": b["delta_mse"], "ci_lo": b["ci95"][0], "ci_hi": b["ci95"][1],
                      "relative": b["relative_delta_mse"], "rel_ci_lo": b["relative_ci95"][0], "rel_ci_hi": b["relative_ci95"][1]})
O = ROOT / "outputs/external_reconstruction_posthoc_foundation/analysis_validation"; O.mkdir(parents=True, exist_ok=True)
M = pd.DataFrame(rows); D = pd.DataFrame(drows); M.to_csv(O / "metrics.csv", index=False); D.to_csv(O / "delta_vs_raw2492.csv", index=False)
piv = M[M.fraction == 0.5].groupby("arm")[["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]].agg(["mean", "std"]).round(6)
full = M.pivot_table(index="arm", columns="fraction", values="mse", aggfunc="mean").round(6)
dm = D.groupby("arm")[["delta_mse_vs_raw2492", "ci_lo", "ci_hi", "relative"]].mean().round(6)
txt = "# Post-hoc GSE40279 arms, VALIDATION only (n=66), mean over seeds 17/42/97\n\n## MSE@0.50 and secondary metrics (mean, sd over seeds)\n\n" + piv.to_markdown() + \
      "\n\n## MSE by mask fraction (mean over seeds)\n\n" + full.to_markdown() + "\n\n## delta MSE@0.50 = arm - raw2492 (positive = raw2492 lower error); mean over seeds of per-seed estimate and per-seed paired-bootstrap CI bounds\n\n" + dm.to_markdown() + "\n"
(O / "summary.md").write_text(txt); print(txt)
