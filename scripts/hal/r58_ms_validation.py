#!/usr/bin/env python3
"""R58 multi-seed: validation summary of the NTv3 2026 evaluation networks per seed (mask 0.50, seen patients; held-out loci for the chr20-22 runs), read from the stored
metrics.json of each run dir (no data read, no test). Prints the table, writes outputs/r58_ms/validation_summary.csv and exits 1 if a new seed is more than 5% (relative MSE)
away from seed 17 (a diverged or wrongly configured run; the 2025 seed spread is 0.1-0.2%).
  python scripts/hal/r58_ms_validation.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2]
ROOT = "outputs/ntv3_v2/{fam}/benchmark/masking/tcga_array_genomewide/{arm}/native_frozen"
rows = []
for fam, view, arms in (("masking", "seen", ("ntv3_v2_pre", "ntv3_v2_post")), ("unseen_chr20_22", "unseen_locus", ("ntv3_v2_pre",))):
    for arm in arms:
        for sd in sorted((R / ROOT.format(fam=fam, arm=arm)).glob("seed_*")):
            runs = [d for d in sorted(sd.glob("*")) if (d / "checkpoints/best.pt").is_file() and (d / "history.json").is_file()]
            if not runs:
                continue
            h = json.loads((runs[-1] / "history.json").read_text())
            m = json.loads((runs[-1] / f"evaluation/validation/{view}/mask_0.50/metrics.json").read_text())
            rows.append({"family": fam, "arm": arm, "seed": int(sd.name[5:]), "epochs": len(h), "mse": m["mse"], "skill_vs_prior": m["skill_vs_prior"], "mac_pcc": m["mac_pcc"], "run": runs[-1].name})
d = pd.DataFrame(rows); (R / "outputs/r58_ms").mkdir(parents=True, exist_ok=True); d.to_csv(R / "outputs/r58_ms/validation_summary.csv", index=False)
print(d.round(5).to_string(index=False))
bad = []
for (fam, arm), g in d.groupby(["family", "arm"]):
    ref = g[g.seed == 17].mse.iloc[0]
    bad += [f"{fam} {arm} seed {r.seed}: mse {r.mse:.5f} vs seed 17 {ref:.5f}" for r in g.itertuples() if r.seed != 17 and (abs(r.mse / ref - 1) > 0.05 or r.epochs != 120)]
sys.exit("STOP: " + "; ".join(bad) if bad else 0)
