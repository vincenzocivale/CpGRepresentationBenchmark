#!/usr/bin/env python3
"""Held-out loci chr20-22 (R10) summary for Fig. 5d,e (CPU only, reads metrics.json and the probe_prior results.csv files).

Outputs in outputs/unseen_chr20_22/:
  summary_runs.csv        one row per arm x seed x view x mask fraction (validation patients): arm, seed, view in {seen, unseen}, mask_fraction,
                          skill_vs_prior (global train-patients x train-loci prior for the unseen view, empirical train-patient prior for the seen view),
                          prior_policy, mae, mac_pcc (within-CpG correlation across samples), mas_pcc, mse, n_pairs
  summary_probe_prior.csv probe_prior/results.csv (seed 17) and probe_prior/seed_<s>/results.csv stacked, with a seed column
  python scripts/hal/unseen_loci_summary.py
"""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / os.environ.get("UNSEEN_OUT", "outputs/unseen_chr20_22")
W = ROOT / os.environ.get("UNSEEN_WRITE", os.environ.get("UNSEEN_OUT", "outputs/unseen_chr20_22"))  # R58 multi-seed: UNSEEN_WRITE = new folder, the seed-17 tables are not rewritten  # R55: UNSEEN_OUT=outputs/ntv3_v2/unseen_chr20_22 summarises only the v2 runs


def main():
    rows = []
    for seed_dir in sorted((OUT / "benchmark/masking/tcga_array_genomewide").glob("*/native_frozen/seed_*")):
        runs = sorted(seed_dir.glob("*/evaluation"))
        if not runs:
            continue
        if len(runs) > 1:
            print(f"note: {len(runs)} runs in {seed_dir}, using the latest")
        for f in sorted(runs[-1].glob("*/*/mask_*/metrics.json")):
            r = json.loads(f.read_text())
            rows.append(dict(arm=seed_dir.parts[-3], seed=int(seed_dir.name[5:]), view={"unseen_locus": "unseen"}.get(r["view"], r["view"]),
                             mask_fraction=r["mask_fraction"], skill_vs_prior=r["skill_vs_prior"], prior_policy=r["prior_policy"], mae=r["mae"],
                             mac_pcc=r["mac_pcc"], mas_pcc=r["mas_pcc"], mse=r["mse"], n_pairs=r["n_pairs"]))
    d = pd.DataFrame(rows).sort_values(["arm", "seed", "view", "mask_fraction"])
    W.mkdir(parents=True, exist_ok=True); d.to_csv(W / "summary_runs.csv", index=False)

    pp = []
    for f in [OUT / "probe_prior/results.csv", *sorted((OUT / "probe_prior").glob("seed_*/results.csv"))]:
        if not f.exists():  # no probe-prior run under UNSEEN_OUT (R55)
            continue
        seed = 17 if f.parent.name == "probe_prior" else int(f.parent.name[5:])
        pp.append(pd.read_csv(f).assign(seed=seed))
    if pp:
        pd.concat(pp).to_csv(W / "summary_probe_prior.csv", index=False)

    u = d[(d.view == "unseen") & (d.mask_fraction == 0.5)]
    print(u.pivot(index="arm", columns="seed", values="mac_pcc").round(3).to_string())


if __name__ == "__main__":
    main()
