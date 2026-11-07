#!/usr/bin/env python3
"""A4 diagnostics (validation split only): per-cohort beta variance, normalized MSE, mask nesting across fractions.
Cohorts: GSE40279 (posthoc AlphaGenome seed run) vs TCGA (posthoc AlphaGenome seed run), VALIDATION predictions only.
Writes outputs/external_reconstruction_posthoc_foundation/a4_diagnostics/{a4.json,a4.md}."""
import glob, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RUNS = {
 "GSE40279": "outputs/external_reconstruction_posthoc_alphagenome/benchmark/masking/external_gse40279_v1/alphagenome_locus/native_frozen/seed_{s}/*",
 "TCGA": "outputs/regulatory_confirmation_posthoc_alphagenome/benchmark/masking/tcga_array_genomewide/alphagenome_locus/native_frozen/seed_{s}/*",
}
FR = ["0.15", "0.30", "0.50", "0.70", "0.90"]
UNIVERSE = {"GSE40279": 408017, "TCGA": 408399}
out = {}
for coh, pat in RUNS.items():
    out[coh] = {"per_seed": {}}
    for s in (17, 42, 97):
        d = Path(glob.glob(str(ROOT / pat.format(s=s)))[0])
        rows, sets = {}, {}
        for f in FR:
            z = np.load(d / f"evaluation/validation/seen/mask_{f}/predictions.npz")
            t, p, pr = z["target"].astype(np.float64), z["prediction"].astype(np.float64), z["prior_prediction"].astype(np.float64)
            mse = ((p - t) ** 2).mean(); pmse = ((pr - t) ** 2).mean(); var = t.var()
            per_pat = ((p - t) ** 2).mean(1)
            rows[f] = {"n_pairs": int(t.size), "target_mean": float(t.mean()), "target_var_total": float(var), "mse": float(mse),
                       "prior_mse": float(pmse), "nmse_total_var": float(mse / var), "r2_total_var": float(1 - mse / var),
                       "nmse_vs_prior(=mse/prior_mse)": float(mse / pmse), "mse_se_over_patients": float(per_pat.std(ddof=1) / np.sqrt(len(per_pat)))}
            sets[f] = {int(si): set(c.tolist()) for si, c in zip(z["sample_index"], z["target_matrix_column"])}
        nest = {}
        for a, b in (("0.15", "0.30"), ("0.30", "0.50"), ("0.50", "0.70"), ("0.70", "0.90"), ("0.15", "0.90")):
            cont, jac = [], []
            for si in sets[a]:
                A, B = sets[a][si], sets[b][si]
                cont.append(len(A & B) / len(A)); jac.append(len(A & B) / len(A | B))
            # expected containment of A in B if independent draws from the universe: |B|/N
            nb = len(next(iter(sets[b].values())))
            nest[f"{a}->{b}"] = {"frac_of_small_mask_targets_in_larger": float(np.mean(cont)), "jaccard": float(np.mean(jac)),
                                 "expected_if_independent": nb / UNIVERSE[coh], "nested_exactly": bool(min(cont) == 1.0)}
        out[coh]["per_seed"][s] = {"fractions": rows, "nesting": nest}
# whole-matrix cohort variance (all loci x train-split patients) for GSE40279; TCGA from eval targets only
import h5py
with h5py.File(ROOT / "data/derived/external_gse40279_v1/methylation.h5", "r") as h, np.load(ROOT / "data/derived/external_gse40279_v1/patients_external_gse40279_v1.npz") as z:
    tr = np.sort(z["train"]); b = h["beta"][tr, :].astype(np.float64)
    out["GSE40279"]["train_matrix"] = {"n_patients": int(len(tr)), "global_var": float(b.var()), "mean_per_locus_between_patient_var": float(b.var(0).mean()),
        "mean_beta": float(b.mean())}
OUTD = ROOT / "outputs/external_reconstruction_posthoc_foundation/a4_diagnostics"; OUTD.mkdir(parents=True, exist_ok=True)
(OUTD / "a4.json").write_text(json.dumps(out, indent=2))
L = ["| cohort | seed | frac | target var | MSE | MSE/var | R2 | prior MSE | MSE/prior MSE | MSE SE (patients) |", "|---|---|---|---|---|---|---|---|---|---|"]
for c, v in out.items():
    for s_, r in v["per_seed"].items():
        for f, x in r["fractions"].items():
            L.append(f"| {c} | {s_} | {f} | {x['target_var_total']:.4f} | {x['mse']:.5f} | {x['nmse_total_var']:.4f} | {x['r2_total_var']:.4f} | {x['prior_mse']:.5f} | {x['nmse_vs_prior(=mse/prior_mse)']:.3f} | {x['mse_se_over_patients']:.5f} |")
L += ["", "Nesting (seed 17): fraction of the smaller mask's targets contained in the larger mask's targets (same patient)", ""]
for c, v in out.items():
    for k, x in v["per_seed"][17]["nesting"].items():
        L.append(f"- {c} {k}: containment {x['frac_of_small_mask_targets_in_larger']:.3f} (independent expectation {x['expected_if_independent']:.4f}), nested={x['nested_exactly']}")
L += ["", "GSE40279 train matrix: " + json.dumps(out["GSE40279"]["train_matrix"])]
(OUTD / "a4.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
