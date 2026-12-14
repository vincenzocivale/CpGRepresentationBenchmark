#!/usr/bin/env python3
"""R58 multi-seed: training configs of the missing seeds of the NTv3 2026 evaluation networks (copy of the seed-17 config; only experiment.name and training.seed differ,
plus save_epoch_checkpoints: false for the masking runs to spare the dune disk, as the held-out configs already have). Same output_root as the seed-17 runs: the new run
dirs are .../seed_42 and .../seed_97 next to seed_17, which is not touched (every analysis script finds runs by arm/seed in that layout).
Seeds follow the 2025 arms: main masking network 17/42/97 for both arms; held-out chr20-22 17/42/97 for NTv3-pre only (2025 NTv3-post had seed 17 only there).
Reads configs/experiments/ntv3_v2/{masking,unseen_chr20_22}/<arm>__seed17.yaml, writes configs/experiments/r58_ms/<family>/<arm>__seed<s>.yaml.
  python scripts/hal/r58_ms_make_configs.py
"""
from pathlib import Path

import yaml

R = Path(__file__).resolve().parents[2]
PLAN = {"masking": {"ntv3_v2_pre": (42, 97), "ntv3_v2_post": (42, 97)}, "unseen_chr20_22": {"ntv3_v2_pre": (42, 97)}}
for fam, arms in PLAN.items():
    for arm, seeds in arms.items():
        base = yaml.safe_load((R / f"configs/experiments/ntv3_v2/{fam}/{arm}__seed17.yaml").read_text())
        for s in seeds:
            c = yaml.safe_load(yaml.safe_dump(base))
            assert c["training"]["seed"] == 17 and c["experiment"]["name"].endswith("__seed17"), (fam, arm)
            c["experiment"]["name"] = c["experiment"]["name"].replace("__seed17", f"__seed{s}")
            c["training"]["seed"] = s
            c["training"]["save_epoch_checkpoints"] = False
            p = R / f"configs/experiments/r58_ms/{fam}/{arm}__seed{s}.yaml"; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(yaml.safe_dump(c, sort_keys=True)); print(p.relative_to(R))
