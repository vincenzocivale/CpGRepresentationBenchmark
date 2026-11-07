#!/usr/bin/env python3
"""B4: run the frozen masking benchmark (3 decoder seeds) for B4 representation names, skipping runs that already finished.

  python scripts/b4_run_decoders.py b4_l0_func b4_l0_perm --parallel 3
A run counts as finished when evaluation/validation/summary.json exists in a run dir under the arm's output folder for that seed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path("outputs/b4_training_objective/benchmark/masking/tcga_array_genomewide")


def done(name, s):
    return any((d / "evaluation/validation/summary.json").exists() for d in (BASE / name / "native_frozen" / f"seed_{s}").glob("*"))


def run(job):
    name, s = job
    if done(name, s):
        return name, s, "skip"
    log = Path(f"outputs/b4_training_objective/logs/dec_{name}_s{s}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(["nice", "-n", "10", sys.executable, "scripts/run_masking_benchmark.py", "--config",
                            f"configs/experiments/b4/{name}__seed{s}.yaml", "--mode", "all"], stdout=f, stderr=subprocess.STDOUT)
    return name, s, r.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()
    jobs = [(n, s) for n in a.names for s in (17, 42, 97)]
    with ThreadPoolExecutor(a.parallel) as ex:
        for r in ex.map(run, jobs):
            print(r, flush=True)
