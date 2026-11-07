#!/usr/bin/env python3
"""Sequential reconstruction queue: ONE GPU run at a time, each under the shared extraction lock.
Skips runs with a done-marker; a run whose store/config is not ready yet is deferred and retried (pass 2+). Order = primaries x 3 seeds, then seed-17 sensitivities.
  nohup python scripts/run_gpu_queue.py >> outputs/logs/gpu_queue.log 2>&1 &"""
import json, subprocess, sys, time, os, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
M, DONE, LOCK = ROOT / "configs/experiments/masking", ROOT / "outputs/logs/gpu_queue_done", "/data2/home/vcivale/.gpu_extract.lock"
R = ROOT / "configs/experiments/regulatory_raw2492/tcga"
S = (17, 42, 97)
QUEUE = ([(f"raw2492_s{s}", R / f"regulatory_raw2492__seed{s}.yaml") for s in S]
         + [(f"enformer_latent_s{s}", M / f"enformer_latent__seed{s}.yaml") for s in S]
         + [(f"sei_func_s{s}", M / f"sei_func_s{s}_m50.yaml") for s in S]
         + [(f"ntv3post_latent_s{s}", M / f"ntv3_post_latent__seed{s}.yaml") for s in S]
         + [("sei_latent_s17", M / "sei_latent_s17_m50.yaml"), ("enformer_func_s17", M / "enformer_functional__seed17.yaml"),
            ("ntv3post_func_s17", M / "ntv3_post_functional__seed17.yaml"), ("ntv3pre_latent_s17", M / "ntv3_pre_latent__seed17.yaml")])

def ready(cfg: Path) -> bool:
    if not cfg.exists(): return False
    c = yaml.safe_load(cfg.read_text()); r = c["representation"]
    return Path(ROOT / r["store_h5"]).exists() and "FILL" not in str(r.get("provenance", {}).get("sha256", ""))

DONE.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
for p in range(1, 30):
    pending = [(n, c) for n, c in QUEUE if not (DONE / n).exists() and not (DONE / (n + ".failed")).exists()]
    if not pending: print("QUEUE_DONE", flush=True); break
    ran = False
    for name, cfg in pending:
        if not ready(cfg): print(time.ctime(), "defer", name, flush=True); continue
        print(time.ctime(), "start", name, flush=True)
        rc = subprocess.call(["flock", LOCK, "nice", "-n", "5", sys.executable, "scripts/run_masking_benchmark.py",
                              "--config", str(cfg), "--mode", "all"], cwd=ROOT, env=env)
        (DONE / (name if rc == 0 else name + ".failed")).write_text(json.dumps({"rc": rc, "t": time.ctime()}))
        print(time.ctime(), "end", name, "rc", rc, flush=True); ran = True
    if not ran: time.sleep(1800)  # only deferred runs left (waiting for NTv3 stores)
