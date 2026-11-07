#!/usr/bin/env python3
"""B4 Level 1 driver: for each (seed, arm) -> train backbone -> extract store -> write configs -> launch 3 decoder runs (background).

  python scripts/b4_pipeline.py --seeds 101 --arms A B C D [--gpu-lock FILE] [--device cuda]
Idempotent: skips stages whose outputs exist. GPU stages (train, extract) run one at a time under flock on the shared GPU lock.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PY = sys.executable
BB = Path("outputs/b4_training_objective/backbones")
REPS = Path("data/cache/representations")


def sh(cmd, lock=None):
    cmd = ["flock", lock, *cmd] if lock else cmd
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101])
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--gpu-lock", default="/data2/home/vcivale/.gpu_extract.lock")
    ap.add_argument("--no-decoders", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    for s in a.seeds:
        for arm in a.arms:
            name, out = f"b4_{arm}_bs{s}", BB / f"{arm}_s{s}"
            if not (out / "DONE").exists():
                sh([PY, "-u", "scripts/b4_train_backbone.py", "--arm", arm, "--seed", str(s), "--steps", str(a.steps), "--remat", "--out", str(out)], a.gpu_lock)
            if not (REPS / f"{name}.h5.json").exists():
                sh([PY, "-u", "scripts/b4_extract_backbone.py", "--name", name, "--ckpt", str(out / "backbone.pt"),
                    "--supervision", f"b4 continued MLM arm {arm}, seed {s}"], a.gpu_lock)
            sh([PY, "scripts/b4_make_configs.py", name])
            if not a.no_decoders:
                subprocess.Popen(["nohup", PY, "-u", "scripts/b4_run_decoders.py", name, "--parallel", "3"],
                                 stdout=open(f"outputs/b4_training_objective/logs_dec_{name}.txt", "w"), stderr=subprocess.STDOUT)
