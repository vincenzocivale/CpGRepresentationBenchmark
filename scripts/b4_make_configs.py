#!/usr/bin/env python3
"""B4: register a B4 embedding store as a representation arm and write the 3 frozen-benchmark masking configs (validation-only).

  python scripts/b4_make_configs.py b4_l0_func [b4_l0_perm ...]      # store = data/cache/representations/<name>.h5 (+ .h5.json)
Config = copy of ntv3_pre_latent__seed42.yaml with only experiment.name / output_root / representation / training.seed changed.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

TEMPLATE = Path("configs/experiments/masking/ntv3_pre_latent__seed42.yaml")
CATALOG = Path("configs/representations/b4.yaml")
OUT = Path("configs/experiments/b4")
ROOT_OUT = "outputs/b4_training_objective/benchmark"


def main(names):
    import json
    OUT.mkdir(parents=True, exist_ok=True)
    cat = yaml.safe_load(CATALOG.read_text()) if CATALOG.exists() else {"representations": {}}
    base = yaml.safe_load(TEMPLATE.read_text())
    for name in names:
        store = Path(f"data/cache/representations/{name}.h5")
        meta = json.loads(Path(str(store) + ".json").read_text())
        rep = {"name": name, "family": "genomic_fm", "track": "native_frozen", "component": "locus_only", "mode": "precomputed",
               "store_h5": str(store), "source": meta.get("source", f"B4 arm {name}"),
               "provenance": {"genome_build": "GRCh38", "patient_specific": False, "reference_genome_only": True,
                              "supervision": meta.get("supervision", "b4"), "locus_fit_scope": "b4_heldout_chr8_chr9",
                              "dim": int(meta["native_dim"]), "role": "b4_training_objective_ablation", "sha256": meta["sha256"]}}
        cat["representations"][name] = {**rep}
        for s in (17, 42, 97):
            c = copy.deepcopy(base)
            c["experiment"]["name"] = f"{name}_s{s}_m50"
            c["experiment"]["output_root"] = ROOT_OUT
            c["representation"] = {k: v for k, v in rep.items() if k != "name"} | {"name": name}
            c["representation"]["provenance"] = {k: v for k, v in rep["provenance"].items() if k != "genome_build"} | {"dim": rep["provenance"]["dim"]}
            c["training"]["seed"] = s
            (OUT / f"{name}__seed{s}.yaml").write_text(yaml.safe_dump(c, sort_keys=True))
    CATALOG.write_text(yaml.safe_dump(cat, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
