#!/usr/bin/env python3
"""R58 item 5 (and the 'full' reference of item 2): PCA-128 control stores + seed-17 evaluation-network configs for the NTv3 2026 arms (b2 protocol of the 2025 arms:
PCA fitted on the protocol train loci only, 128 d, same network as the main readers, validation view only, nothing written to the 2025 folders).
  stores   build_b1b2_stores.cmd_proj with the two 2026 stores added to its SOURCES   -> data/cache/representations/b1b2/b2_ntv3_v2_{pre,post}_pca128.h5 (CPU, ~15 min each)
  configs  configs/experiments/r58_b2/b2_<arm>_pca128__seed17.yaml (from the 2025 NTv3-post b2 config; output_root outputs/r58_controls/runs)
Training: PYTHONPATH=$PWD/src python scripts/run_masking_benchmark.py --config configs/experiments/r58_b2/b2_<arm>_pca128__seed17.yaml --mode all   (GPU, ~2.5 h on an A100)
Chromatin split of item 2 is scripts/hal/r26_step2_split.py --arm ntv3_v2_post (unchanged script; stores/configs under state_split/ with new names s2_ntv3_v2_post_*).
"""
import argparse
import sys
from argparse import Namespace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import build_b1b2_stores as BB  # noqa: E402

ARMS = {"ntv3_v2_pre": "ntv3_v2_pre_latent_1mb.h5", "ntv3_v2_post": "ntv3_v2_post_latent_1mb.h5"}
TEMPLATE = ROOT / "configs/experiments/b1_b2/b2_ntv3_post_latent_native_pca128__seed17.yaml"
CFG_DIR = ROOT / "configs/experiments/r58_b2"


def stores(a):
    BB.SOURCES.update(ARMS)
    BB.cmd_proj(Namespace(dims=[128], sources=a.arms, methods=["pca"], device=a.device, force=False))


def configs(a):
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for arm in a.arms:
        name = f"b2_{arm}_pca128"
        c = yaml.safe_load(TEMPLATE.read_text())
        c["experiment"].update(name=f"{name}__seed17", output_root="outputs/r58_controls/runs")
        c["representation"].update(name=name, store_h5=f"data/cache/representations/b1b2/{name}.h5", source=f"PCA (train loci only) of {arm} to 128")
        p = CFG_DIR / f"{name}__seed17.yaml"; p.write_text(yaml.safe_dump(c, sort_keys=False)); print(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("stores", stores), ("configs", configs)):
        p = sub.add_parser(n); p.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS)); p.add_argument("--device", default="cpu"); p.set_defaults(fn=f)
    a = ap.parse_args(); a.fn(a)
