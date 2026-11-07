#!/usr/bin/env python3
"""Run the B1/B2 configs (configs/experiments/b1_b2/) with N concurrent jobs, in queue_order.json priority order.

Idempotent: a (arm, seed) is skipped when its validation summary already exists. An arm whose store is not built yet is deferred
(retried until `--wait-stores` seconds pass without progress). Nothing here touches the test split (configs are validation-only).
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/experiments/b1_b2"
RUNS = ROOT / "outputs/b1_b2_baselines/runs/masking/tcga_array_genomewide"
LOGS = ROOT / "outputs/b1_b2_baselines/logs"


def done(arm: str, seed: int) -> bool:
    return bool(glob.glob(str(RUNS / arm / "native_frozen" / f"seed_{seed}" / "*" / "evaluation/validation/summary.json")))


def _configs() -> set[str]:
    import re

    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=False).stdout
    return set(re.findall(r"run_b1b2_arm\.py --config (\S+)", out))


def n_active() -> int:
    return len(_configs())


def active(arm: str, seed: int) -> bool:
    return any(c.endswith(f"/{arm}__seed{seed}.yaml") for c in _configs())


def store_ready(arm: str) -> bool:
    import yaml

    rep = yaml.safe_load((CFG / f"{arm}__seed17.yaml").read_text())["representation"]
    p = ROOT / rep["store_h5"]
    return p.exists() and p.with_suffix(".h5.json").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--only", nargs="*", help="substring filters on arm names")
    ap.add_argument("--max-prio-arms", type=int, default=0, help="0 = all")
    ap.add_argument("--wait-stores", type=int, default=3600)
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    order = json.loads((CFG / "queue_order.json").read_text())
    if a.only:
        order = [x for x in order if any(f in x for f in a.only)]
    pending = [(x, s) for x in order for s in ((17, 42, 97) if x.startswith('b1_') else (17, 42))]  # user decision: B2 = 2 seeds
    running: list[tuple[subprocess.Popen, str, int]] = []
    last_progress = time.time()
    py = sys.executable
    while pending or running:
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                print(time.strftime("%F %T"), "finished", item[1], item[2], "rc", item[0].returncode, flush=True)
                last_progress = time.time()
        while pending and n_active() < a.jobs:
            idx = next((i for i, (arm, s) in enumerate(pending) if done(arm, s) or store_ready(arm)), None)
            if idx is None:
                break
            arm, s = pending.pop(idx)
            if done(arm, s) or active(arm, s):
                continue
            log = open(LOGS / f"{arm}__seed{s}.log", "a")  # noqa: SIM115 (handle lives with the child)
            cmd = ["nice", "-n", "10", py, str(ROOT / "scripts/run_b1b2_arm.py"), "--config", str(CFG / f"{arm}__seed{s}.yaml"), "--mode", "all"]
            running.append((subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), arm, s))
            print(time.strftime("%F %T"), "started", arm, s, flush=True)
            last_progress = time.time()
        if pending and not running and time.time() - last_progress > a.wait_stores:
            print("stores never appeared for:", pending[:5], flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
