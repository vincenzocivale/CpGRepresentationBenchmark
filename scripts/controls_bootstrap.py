#!/usr/bin/env python3
"""Bootstrap intervals for the dimension and locus-identity controls (written 2026-10-23; runs on hal, CPU only).

The controls of Supplementary Table 5 (constant, random Gaussian, per-locus lookup, every representation projected to 128 dimensions)
were reported as point estimates. This script adds uncertainty with the same crossed patient x 1-Mb-block bootstrap as the
pre-specified test (scripts/analyze_test_confirmation_v2.py): validation patients, mask 0.50, seed 17, saved predictions only
(no checkpoint is re-evaluated). Every arm is paired on identical patients, loci, panels and masks; pairing is verified.

Skill = 1 - MSE / MSE(per-CpG training mean), with the reference error of the first native arm for every arm; differences of skill between arms share the reference, so they are paired.
Outputs (--out-dir): controls_skill.csv (skill and 95% CI per arm), controls_contrasts.csv (paired skill differences,
95% CI, two-sided bootstrap P, Holm within each family).

  python scripts/controls_bootstrap.py --out-dir outputs/paper_controls_bootstrap_v1 [--replicates 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_ROOT = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
CTL = "outputs/b1_b2_baselines/runs/masking/tcga_array_genomewide"
NATIVE = ["regulatory_raw2492", "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "alphagenome_locus",
          "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native"]
FUN128 = ["b2_ntv3_post_latent_native_pca128", "b2_alphagenome_locus_pca128", "b2_enformer_latent_native_pca128",
          "b2_regulatory_raw2492_pca128", "b2_sei_latent_native_pca128"]
SEQ128 = ["b2_cpgpt_large_locus_pca128", "b2_ntv3_pre_latent_native_pca128"]
CONTROLS = FUN128 + SEQ128 + ["b1_lookup", "b2_gauss_d128", "b1_constant"]
CTL2 = "outputs/r58_controls/runs/masking/tcga_array_genomewide"  # R58: PCA-128 controls of the NTv3 2026 arms


def contrasts():
    """(arm, reference, family); delta = skill(arm) - skill(reference)."""
    c = [(a, "b2_cpgpt_large_locus_pca128", "fun128_vs_cpgpt128") for a in FUN128]
    c += [(a, "b1_lookup", "vs_lookup") for a in FUN128 + SEQ128]
    c += [("b1_lookup", "b2_gauss_d128", "identity_controls"), ("b2_gauss_d128", "b1_constant", "identity_controls"),
          ("b1_lookup", "b1_constant", "identity_controls")]
    return c


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m); out[o] = adj
    return out


def weights(P, B, reps, seed):
    """Same RNG stream as statistics.paired_bootstrap (interleaved patient / block multinomials)."""
    rng = np.random.default_rng(seed); pw, bw = [], []
    for _ in range(reps):
        pw.append(rng.multinomial(P, np.full(P, 1 / P))); bw.append(rng.multinomial(B, np.full(B, 1 / B)))
    return np.asarray(pw, float), np.asarray(bw, float)


def table(npz: Path, registry: pd.DataFrame, names: np.ndarray) -> pd.DataFrame:
    with np.load(npz) as h:
        col = h["target_matrix_column"]; smp = np.broadcast_to(h["sample_index"][:, None], col.shape)
        t = pd.DataFrame({"patient": names[smp.ravel()], "column": col.ravel(), "target": h["target"].ravel(),
                          "se": (h["prediction"].ravel() - h["target"].ravel()) ** 2,
                          "se_ref": (h["prior_prediction"].ravel() - h["target"].ravel()) ** 2})
    reg = registry.iloc[t.column.to_numpy()]
    t["block"] = reg["chr"].astype(str).to_numpy() + ":" + (reg["pos"].to_numpy() // 1_000_000).astype(str)
    # several panels can evaluate a patient/locus pair more than once: average within the pair (as in prediction_table)
    return t.groupby(["patient", "column", "block"], as_index=False).agg(
        target=("target", "mean"), se=("se", "mean"), se_ref=("se_ref", "mean"), n=("target", "size"))


def one_run(d: Path) -> Path:
    runs = sorted(d.glob("*/evaluation/validation/seen/mask_0.50/predictions.npz"))
    if len(runs) != 1:
        sys.exit(f"{d}: expected one finished run, found {len(runs)}")
    return runs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--manifest", default="configs/experiments/test_confirmation_v2/freeze_manifest.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--v2", action="store_true", help="R58: NTv3 2026 arms (ntv3_v2_*, validation, seed 17) and their PCA-128 controls in place of NTv3 2025")
    a = ap.parse_args()
    if a.v2:
        sw = lambda s: s.replace("ntv3_post_latent_native", "ntv3_v2_post").replace("ntv3_pre_latent_native", "ntv3_v2_pre")
        g = globals()
        for k in ("NATIVE", "FUN128", "SEQ128"): g[k] = [sw(x) for x in g[k]]
        g["CONTROLS"] = g["FUN128"] + g["SEQ128"] + ["b1_lookup", "b2_gauss_d128", "b1_constant"]
    root = Path(a.root); sys.path.insert(0, str(root / "src"))
    from cpg_repr_benchmark.data.methylation import read_axis
    from cpg_repr_benchmark.data.splits import patient_id
    out = root / a.out_dir; out.mkdir(parents=True, exist_ok=True)

    man = yaml.safe_load((root / a.manifest).read_text())
    man2 = json.loads((root / "configs/experiments/test_ntv3_v2_v1/freeze_manifest.json").read_text())["runs"] if a.v2 else {}
    files = {arm: root / (man2 if arm.startswith("ntv3_v2") else man["runs"])[f"{arm}__seed17"]["run_dir"] / "evaluation/validation/seen/mask_0.50/predictions.npz" for arm in NATIVE}
    files.update({arm: one_run(root / (CTL2 if arm.startswith("b2_ntv3_v2") else CTL) / arm / "native_frozen/seed_17") for arm in CONTROLS})
    cfg = yaml.safe_load((files[NATIVE[0]].parents[4] / "resolved_config.yaml").read_text())
    _, names = read_axis(root / cfg["dataset"]["methylation_h5"])
    names = np.asarray([patient_id(x) for x in names])
    registry = pd.read_parquet(root / "outputs/encode_atlas_v1/loci.parquet")

    tabs = {arm: table(f, registry, names) for arm, f in files.items()}
    key = ["patient", "column", "block"]
    ref = tabs[NATIVE[0]].sort_values(key).reset_index(drop=True)
    for arm, t in tabs.items():  # pairing: identical patients, loci, observations, targets and reference forecast
        t = t.sort_values(key).reset_index(drop=True); tabs[arm] = t
        if not (t[key].equals(ref[key]) and np.array_equal(t.n, ref.n) and np.allclose(t.target, ref.target, atol=1e-7)
                and np.allclose(t.se_ref, ref.se_ref, atol=1e-6)):  # float32 rounding of the stored per-CpG mean (<1.2e-7)
            sys.exit(f"{arm}: predictions are not paired with {NATIVE[0]}")
    patients, pi = np.unique(ref.patient, return_inverse=True)
    blocks, bi = np.unique(ref.block, return_inverse=True)
    P, B = len(patients), len(blocks); flat = pi * B + bi
    cell = lambda w: np.bincount(flat, weights=w, minlength=P * B).reshape(P, B)
    nobs = ref.n.to_numpy()
    se_ref_c = cell(nobs * ref.se_ref.to_numpy())
    pw, bw = weights(P, B, a.replicates, a.seed)
    boot = lambda c: np.sum((pw @ c) * bw, 1)
    ref_boot, ref_point = boot(se_ref_c), se_ref_c.sum()
    skill, skill_boot = {}, {}
    for arm, t in tabs.items():
        c = cell(nobs * t.se.to_numpy())
        skill[arm] = 1 - c.sum() / ref_point
        skill_boot[arm] = 1 - boot(c) / ref_boot
    rows = [{"arm": arm, "skill": skill[arm], "ci_lo": np.quantile(skill_boot[arm], .025), "ci_hi": np.quantile(skill_boot[arm], .975),
             "n_patients": P, "n_blocks": B, "n_pairs": len(ref), "replicates": a.replicates} for arm in tabs]
    pd.DataFrame(rows).to_csv(out / "controls_skill.csv", index=False)

    res = []
    for arm, r, fam in contrasts():
        d, e = skill[arm] - skill[r], skill_boot[arm] - skill_boot[r]
        lo, hi = np.quantile(e, [.025, .975])
        p = (1 + np.sum(np.abs(e - d) >= abs(d))) / (1 + len(e))
        res.append({"family": fam, "arm": arm, "reference": r, "delta_skill": d, "ci_lo": lo, "ci_hi": hi, "p_boot": p})
    df = pd.DataFrame(res)
    df["holm_p"] = np.nan
    for fam, g in df.groupby("family"):
        df.loc[g.index, "holm_p"] = holm(g.p_boot.to_numpy())
    df.to_csv(out / "controls_contrasts.csv", index=False)
    print(pd.DataFrame(rows)[["arm", "skill", "ci_lo", "ci_hi"]].round(4).to_string(index=False))
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
