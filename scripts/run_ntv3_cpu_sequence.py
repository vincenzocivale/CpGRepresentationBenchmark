#!/usr/bin/env python3
"""NTv3 latent arms, CPU only, strictly sequential: EWAS post -> EWAS pre -> genomic-context post -> genomic-context pre.
Writes configs/posthoc/ntv3_arms.yaml from the store sidecars first. Done markers make reruns idempotent.
  setsid nohup python scripts/run_ntv3_cpu_sequence.py >> outputs/logs/cpu_experiments/ntv3_sequence.log 2>&1 &"""
import json, os, subprocess, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "outputs/logs/cpu_experiments"
R = ROOT / "data/cache/representations"
PY = "/data2/home/vcivale/miniconda3/envs/cpg-repr-benchmark/bin/python"  # OpenBLAS numpy
ARMS = ["ntv3_post_latent_native", "ntv3_pre_latent_native"]
env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "",
       "OMP_NUM_THREADS": "16", "OPENBLAS_NUM_THREADS": "16", "MKL_NUM_THREADS": "16"}
genv = ["env", "CPG_PROBE_FOLD_JOBS=5", "CPG_PROBE_THREADS=2"]  # fold-parallel probes (identical results); NOT for EWAS (own workers)

yml, arms = ROOT / "configs/posthoc/ntv3_arms.yaml", []
for a in ARMS:
    side = json.loads((R / f"{a}.h5.json").read_text())
    arms.append({"id": a, "role": "posthoc_comparator", "posthoc_comparator": True, "family": "sequence_to_function",
                 "store_h5": f"data/cache/representations/{a}.h5", "sha256": side["sha256"], "dim": int(side["native_dim"]),
                 "dtype": "float16",
                 "provenance": {"source": side.get("extraction_mode", ""), "supervision": side.get("supervision", ""),
                                "locus_fit_scope": "external_pretrained", "patient_specific": False, "genome_build": "GRCh38"}})
yml.write_text("# POST-HOC raw NTv3 latent arms (auto-written from store sidecars)\n" + yaml.safe_dump({"arms": arms}, sort_keys=False))

STEPS = [(f"ewas_{a}", [PY, "scripts/ewas_v3/posthoc_foundation.py", "--arm", a, "--workers", "2"]) for a in ARMS]
STEPS += [(f"gctx_{a}", [*genv, PY, "scripts/run_genomic_context_decodability.py", "fit", "--arm", a]) for a in ARMS]
for n, cmd in STEPS:
    if (L / f"{n}.done").exists():
        continue
    t = time.time()
    print(time.ctime(), "start", n, flush=True)
    with open(L / f"{n}.log", "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if rc == 0:
        (L / f"{n}.done").write_text(time.ctime())
    print(time.ctime(), "end", n, "rc", rc, round(time.time() - t), "s", flush=True)
print("NTV3_SEQUENCE_DONE", flush=True)
