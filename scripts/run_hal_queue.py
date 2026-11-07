#!/usr/bin/env python3
"""Local (hal) GPU queue, ONE job at a time (each job under the shared GPU flock), detached-safe and idempotent.

1) waits for the AlphaGenome functional store (+ sidecar), then fills its sha256 into the configs/registries;
2) runs the jobs of the list sequentially; a done marker is written to outputs/logs/remote_queue_done/<name> (the same
   markers the kingkong runner uses, so a finished job is never repeated there).
Jobs file: `name config_path` per line.
  setsid nohup python scripts/run_hal_queue.py scripts/hal_queue_jobs.txt >> outputs/logs/hal_queue.log 2>&1 &
"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = "/data2/home/vcivale/.gpu_extract.lock"
PY = str(ROOT / ".venv-cpgpt/bin/python")
STORE = ROOT / "data/cache/representations/alphagenome_functional_native.h5"
PLACEHOLDER = "TO_FILL_AFTER_EXTRACTION"
DONE = ROOT / "outputs/logs/remote_queue_done"
LOGS = ROOT / "outputs/logs/hal_queue_logs"
DONE.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%a %b %d %H:%M:%S"), *a, flush=True)


def fill_sha():
    side = ROOT / f"{STORE}.json"
    while not (STORE.exists() and side.exists()):
        time.sleep(300)
    meta = json.loads(side.read_text())
    assert int(meta["native_dim"]) == 4430, meta["native_dim"]
    files = [*(ROOT / "configs/experiments/masking").glob("alphagenome_functional__seed*.yaml"),
             ROOT / "configs/representations/alphagenome_functional.yaml", ROOT / "configs/posthoc/alphagenome_functional_arm.yaml"]
    for f in files:
        t = f.read_text()
        if PLACEHOLDER in t:
            f.write_text(t.replace(PLACEHOLDER, meta["sha256"]))
    log("sha256 filled:", meta["sha256"][:12], "in", len(files), "files")


def main(jobs_file):
    jobs = [l.split()[:2] for l in Path(jobs_file).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if any("alphagenome_functional" in c for _, c in jobs):
        fill_sha()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for name, cfg in jobs:
        if (DONE / name).exists():
            continue
        log("start", name)
        with open(LOGS / f"{name}.log", "w") as f:
            rc = subprocess.call(["flock", LOCK, "nice", "-n", "5", PY, "scripts/run_masking_benchmark.py", "--config", cfg, "--mode", "all"],
                                 cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if rc == 0:
            (DONE / name).write_text(time.ctime())
        log("end", name, "rc", rc)
    log("HAL_QUEUE_DONE")


if __name__ == "__main__":
    main(sys.argv[1])
