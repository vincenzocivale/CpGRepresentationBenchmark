#!/usr/bin/env python3
"""R58 copy of state_split_summary.py: the same summary with the NTv3-post-2026 split runs (and its PCA-128 full run from outputs/r58_controls); R26 step 2 summary (Fig. 5b): reader skill of the chromatin-predictable part (enc128), the orthogonal part (orth128), the full PCA-128
embedding and the CpGPT PCA-128 reference, from the finished masking runs (CPU only, reads metrics.json only).

Inputs: outputs/state_split/runs (s2_<arm>_{enc,orth}128) and outputs/b1_b2_baselines/runs (b2_<arm>_pca128, b2_cpgpt_large_locus_pca128).
Outputs in outputs/paper_state_info_v1/r26_step2/:
  runs.csv     one row per run x split x view x mask fraction: arm, part in {full, chromatin, orthogonal, cpgpt_reference}, seed, split, view,
               mask_fraction, skill_vs_prior, mse
  summary.csv  per arm, split, mask fraction: seed means of each part and the share of the gain over CpGPT kept by the chromatin / orthogonal part,
               share = (skill_part - skill_cpgpt) / (skill_full - skill_cpgpt), over the seeds present for all four runs.
  python scripts/hal/state_split_summary.py
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/paper_state_info_v1/r58/r26_step2"
SPLIT_RUNS = ROOT / "outputs/state_split/runs/masking/tcga_array_genomewide"
BASE_RUNS = ROOT / "outputs/b1_b2_baselines/runs/masking/tcga_array_genomewide"
BASE_RUNS_R58 = ROOT / "outputs/r58_controls/runs/masking/tcga_array_genomewide"
CPGPT = "cpgpt_large_locus"


def read_runs(root, pattern, part_of):
    rows = []
    for d in sorted(root.glob("*")):
        m = re.fullmatch(pattern, d.name)
        if not m:
            continue
        arm, part = part_of(m)
        for seed_dir in sorted((d / "native_frozen").glob("seed_*")):
            runs = sorted(seed_dir.glob("*/evaluation"))
            if not runs:
                continue
            if len(runs) > 1:
                print(f"note: {len(runs)} runs in {seed_dir}, using the latest")
            for f in sorted(runs[-1].glob("*/*/mask_*/metrics.json")):
                r = json.loads(f.read_text())
                rows.append(dict(arm=arm, part=part, seed=int(seed_dir.name[5:]), split=r["patient_view"], view=r["view"],
                                 mask_fraction=r["mask_fraction"], skill_vs_prior=r["skill_vs_prior"], mse=r["mse"]))
    return rows


def main():
    rows = read_runs(SPLIT_RUNS, r"s2_(.+)_(enc|orth)128", lambda m: (m[1], "chromatin" if m[2] == "enc" else "orthogonal"))
    split_arms = {r["arm"] for r in rows}
    for base in (BASE_RUNS, BASE_RUNS_R58):
        rows += read_runs(base, r"b2_(.+)_pca128", lambda m: (m[1], "cpgpt_reference" if m[1] == CPGPT else "full"))
    df = pd.DataFrame(rows)
    df = df[(df.part == "cpgpt_reference") | df.arm.isin(split_arms)]
    OUT.mkdir(parents=True, exist_ok=True)
    key = ["split", "view", "mask_fraction"]
    df = df.sort_values(["arm", "part", "seed"] + key)
    df.to_csv(OUT / "runs.csv", index=False)

    ref = df[df.part == "cpgpt_reference"].drop(columns=["arm", "part"]).rename(columns={"skill_vs_prior": "cpgpt", "mse": "mse_cpgpt"})
    out = []
    for arm in sorted(split_arms):
        w = df[df.arm == arm].pivot_table(index=["seed"] + key, columns="part", values="skill_vs_prior").reset_index()
        w = w.merge(ref[["seed"] + key + ["cpgpt"]], on=["seed"] + key).dropna(subset=["full", "chromatin", "orthogonal", "cpgpt"])
        for k, g in w.groupby(key):
            den = g.full - g.cpgpt
            out.append(dict(arm=arm, split=k[0], view=k[1], mask_fraction=k[2], n_seeds=len(g), seeds="/".join(map(str, g.seed)),
                            full=g.full.mean(), chromatin=g.chromatin.mean(), orthogonal=g.orthogonal.mean(), cpgpt_reference=g.cpgpt.mean(),
                            share_chromatin=((g.chromatin - g.cpgpt) / den).mean(), share_orthogonal=((g.orthogonal - g.cpgpt) / den).mean()))
    s = pd.DataFrame(out)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s[s.mask_fraction == 0.5].round(3).to_string())


if __name__ == "__main__":
    main()
