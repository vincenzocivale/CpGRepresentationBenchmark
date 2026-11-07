#!/usr/bin/env python3
"""Unattended CPU-only experiments (no GPU): mean-beta ridge, bioval v2 endpoints, EWAS v3 foundation panel.
Jobs run through a small worker pool; a failing job never stops the others; done-markers make reruns idempotent.
Sei jobs are ordered last (heaviest). NTv3 arms are NOT included: add configs/posthoc/ntv3_arms.yaml and rerun.
  nohup python scripts/run_cpu_experiments_overnight.py >> outputs/logs/cpu_experiments/driver.log 2>&1 &"""
import os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "outputs/logs/cpu_experiments"
L.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "",
       "OMP_NUM_THREADS": "16", "OPENBLAS_NUM_THREADS": "16", "MKL_NUM_THREADS": "16"}
PY = "/data2/home/vcivale/miniconda3/envs/cpg-repr-benchmark/bin/python"  # OpenBLAS numpy (the .venv-cpgpt numpy has a single-thread reference BLAS, ~30x slower)
OLD = ["regulatory_histone_dnase", "cpgpt_large_locus", "deepcpg_dna_locus", "alphagenome_locus", "regulatory_raw2492"]
NEW = ["enformer_latent_native", "enformer_functional_native", "sei_latent_native", "sei_functional_native"]
BV = ["--endpoint", "fantom5_membership", "--endpoint", "microc_H1_intra10kb", "--endpoint", "rt_consensus"]


def bioval(a):
    return ["env", "CPG_PROBE_FOLD_JOBS=5", "CPG_PROBE_THREADS=2", PY, "scripts/bioval_v2/run_evaluation.py", "--arm", a, "--out-root", "outputs/bioval_v2_posthoc_foundation", "--threads", "8", *BV]


def ewas(a, w):
    return [PY, "scripts/ewas_v3/posthoc_foundation.py", "--arm", a, "--workers", str(w)]


J = [(f"meanbeta_{a}", [PY, "scripts/run_mean_beta_decodability.py", "fit", "--arm", a]) for a in OLD + NEW[:2]]
J += [(f"bioval_{a}", bioval(a)) for a in NEW[:2]] + [(f"ewas_{a}", ewas(a, 4)) for a in NEW[:2]]
J += [(f"meanbeta_{a}", [PY, "scripts/run_mean_beta_decodability.py", "fit", "--arm", a]) for a in NEW[2:]]
J += [(f"bioval_{a}", bioval(a)) for a in NEW[2:]] + [(f"ewas_{a}", ewas(a, 2)) for a in NEW[2:]]


def run(j):
    n, cmd = j
    d = L / f"{n}.done"
    if d.exists():
        return n, "skipped(done)"
    while int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) < 400 * 2**20:  # kB: keep >=400 GB free
        time.sleep(120)
    t = time.time()
    print(time.ctime(), "start", n, flush=True)
    with open(L / f"{n}.log", "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if rc == 0:
        d.write_text(time.ctime())
    print(time.ctime(), "end", n, "rc", rc, round(time.time() - t), "s", flush=True)
    return n, "done" if rc == 0 else f"FAILED rc={rc}"


# ponytail: 8 parallel jobs (jobs are mostly single-thread-bound) x 16 threads (Sei ridge ~120 GB, Sei EWAS ~70 GB/worker fit in 1.4 TB); raise if the server stays idle
with ThreadPoolExecutor(3) as ex:  # 3 jobs: peak RAM with Sei ridge (~120 GB) + 2 Sei EWAS (2 workers x ~70 GB) stays < ~400 GB on a shared server
    J = [j for j in J if not j[0].startswith("meanbeta_")]  # mean-beta dropped (not a wanted experiment)
    J.sort(key=lambda j: 1 if 'sei_' in j[0] else 0)  # Enformer/AlphaGenome-sized jobs first, Sei last
    res = dict(ex.map(run, J))
with open(L / "analyze.log", "w") as f:
    rc = subprocess.call([PY, "scripts/run_mean_beta_decodability.py", "analyze"], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
res["analyze_mean_beta"] = "done" if rc == 0 else f"FAILED rc={rc}"
(L / "STATUS.md").write_text(
    "# CPU experiments status\n\n" + "\n".join(f"- {k}: {v}" for k, v in res.items())
    + "\n\nOutputs: outputs/mean_beta_decodability_v1/, outputs/bioval_v2_posthoc_foundation/, outputs/ewas_v3_posthoc_foundation/\n"
    "NTv3 arms: not included (stores pending); add configs/posthoc/ntv3_arms.yaml and rerun.\n")
print("ALL_DONE", flush=True)
