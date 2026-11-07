#!/usr/bin/env python3
"""TCGA reconstruction configs for the Histone+DNase RAW 2,492-track arm (no SVD), same protocol as the frozen/post-hoc arms.
Only the representation block differs; outputs go to a new root. External GSE40279 test is NOT touched (already consumed)."""
import sys
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark.experiments import confirmation_matrix as cm

STORE = "data/cache/representations/regulatory_histone_dnase__raw2492.h5"
ARM = dict(id="regulatory_raw2492", role="main", family="regulatory", dim=2492, store_h5=STORE, sha256=sys.argv[1],
           provenance=dict(source="ENCODE Histone+DNase binary tracks, raw 2,492 columns, no compression (scripts/build_posthoc_regulatory_dimcontrol.py --kind raw2492)",
                           supervision="none (measured functional annotations, label-free)", locus_fit_scope="none"))
OUT = ROOT / "configs/experiments/regulatory_raw2492/tcga"
spec = cm.load_matrix(ROOT / "configs/experiments/regulatory_confirmation_matrix/matrix.yaml")
template = yaml.safe_load((ROOT / spec["protocol"]["template"]).read_text())
for seed in spec["seeds"]:
    cfg = cm.build_config(spec, ARM, seed, ROOT)
    cm.check_config(cfg, template, spec, ARM["id"], seed)
    cfg["experiment"]["name"] = f"raw2492_tcga__seed{seed}"
    cfg["experiment"]["output_root"] = "outputs/regulatory_raw2492_reconstruction/benchmark"
    p = OUT / f"regulatory_raw2492__seed{seed}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", p.relative_to(ROOT))
