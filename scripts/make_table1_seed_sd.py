"""A8: per-arm seed SD for the TCGA test-confirmation v2 table. Read-only on outputs/test_confirmation_v2/analysis/metrics_all_masks_test.csv."""
import sys
import pandas as pd
from pathlib import Path

A = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/test_confirmation_v2/analysis")
# arm: (display, dim, class); dims read from data/cache/representations/*.h5
META = {
    "regulatory_raw2492": ("Histone+DNase raw", 2492, "functional (ENCODE tracks)"),
    "alphagenome_locus": ("AlphaGenome", 1536, "sequence-to-function"),
    "enformer_latent_native": ("Enformer", 3072, "sequence-to-function"),
    "sei_latent_native": ("Sei", 15360, "sequence-to-function"),
    "ntv3_post_latent_native": ("NTv3-post", 1536, "sequence-to-function"),
    "ntv3_pre_latent_native": ("NTv3-pre", 1536, "sequence foundation"),
    "cpgpt_large_locus": ("CpGPT-large", 512, "sequence foundation"),
    "deepcpg_dna_locus": ("DeepCpG-DNA", 128, "sequence-derived"),
    "caduceus_ph_locus": ("Caduceus-Ph", 256, "sequence foundation"),
    "ntv3_v2_post": ("NTv3-post 2026", 1024, "sequence-to-function"),
    "ntv3_v2_pre": ("NTv3-pre 2026", 1024, "sequence foundation"),
}
M = ["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]
d = pd.read_csv(A / "metrics_all_masks_test.csv")
g = d.groupby(["arm", "mask"])
rows = []
for (arm, mask), x in g:
    r = {"arm": arm, "label": META[arm][0], "dim": META[arm][1], "class": META[arm][2], "mask": mask, "n_seeds": len(x)}
    for m in M:
        r[f"{m}_mean"], r[f"{m}_sd"] = x[m].mean(), x[m].std(ddof=1)
    r["mse_min"], r["mse_max"] = x.mse.min(), x.mse.max()
    rows.append(r)
L = pd.DataFrame(rows)
L.to_csv(A / "table1_seed_sd_long.csv", index=False)
W = L[L["mask"] == 0.5].sort_values("mse_mean")
W.to_csv(A / "table1_seed_sd.csv", index=False)

f = lambda r, m, p: f"{r[m + '_mean']:.{p}f} ± {r[m + '_sd']:.{p}f}"
md = ["# Table 1 with seed SD (TCGA test, mask 0.50, 3 decoder seeds)", "",
      "| Arm | Dim | Class | MSE (x1e-2) mean ± SD | MSE min–max (x1e-2) | MAE | MAS-PCC | MAC-PCC | Skill vs prior |", "|---|---|---|---|---|---|---|---|---|"]
for _, r in W.iterrows():
    md.append(f"| {r.label} | {r.dim if pd.notna(r.dim) else 'n/a'} | {r['class']} | {r.mse_mean*100:.3f} ± {r.mse_sd*100:.3f} | {r.mse_min*100:.3f}–{r.mse_max*100:.3f} | "
              f"{f(r,'mae',4)} | {f(r,'mas_pcc',4)} | {f(r,'mac_pcc',4)} | {f(r,'skill_vs_prior',4)} |")
md += ["", "SD is the sample SD (ddof=1) over the 3 decoder seeds (17, 42, 97) on one fixed patient/locus split. Seeds are not independent replicates: they capture decoder/optimizer initialisation only, not split or sampling variability. Patient/locus sampling uncertainty is addressed by the paired bootstrap CIs in `paired_delta_mse_test.csv`.",
       "Other masking fractions: `table1_seed_sd_long.csv` (long format: arm x mask, mean/SD for every metric)."]
(A / "table1_seed_sd.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
