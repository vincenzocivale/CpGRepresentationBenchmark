#!/usr/bin/env python3
"""Follow-up CPU-only driver (runs next to run_cpu_experiments_overnight.py):
 1) genomic-context decodability for the Sei/Enformer raw arms (stores exist now);
 2) polls for the NTv3 stores (final .h5 + .h5.json, never a .tmp.h5), writes configs/posthoc/ntv3_arms.yaml from the sidecars,
    then runs mean-beta ridge, bioval v2 (3 endpoints), EWAS v3 and genomic-context for each NTv3 arm as it appears;
 3) at the end: mean-beta `analyze`, genomic-context `analyze`, and outputs/logs/cpu_experiments/STATUS_followup.md.
  setsid nohup python scripts/run_cpu_experiments_followup.py >> outputs/logs/cpu_experiments/followup.log 2>&1 &"""
import json, os, subprocess, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "outputs/logs/cpu_experiments"
L.mkdir(parents=True, exist_ok=True)
R = ROOT / "data/cache/representations"
env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "",
       "OMP_NUM_THREADS": "16", "OPENBLAS_NUM_THREADS": "16", "MKL_NUM_THREADS": "16"}
PY = "/data2/home/vcivale/miniconda3/envs/cpg-repr-benchmark/bin/python"  # OpenBLAS numpy (the .venv-cpgpt numpy has a single-thread reference BLAS, ~30x slower)
NOW = ["enformer_latent_native", "sei_latent_native"]  # functional arms dropped from the non-reconstruction analyses (user decision)
NTV3 = ["ntv3_post_latent_native", "ntv3_pre_latent_native"]
BV = ["--endpoint", "fantom5_membership", "--endpoint", "microc_H1_intra10kb", "--endpoint", "rt_consensus"]
res = {}


def step(name, cmd):
    d = L / f"{name}.done"
    if d.exists():
        res[name] = "skipped(done)"
        return
    t = time.time()
    print(time.ctime(), "start", name, flush=True)
    with open(L / f"{name}.log", "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if rc == 0:
        d.write_text(time.ctime())
    res[name] = "done" if rc == 0 else f"FAILED rc={rc}"
    print(time.ctime(), "end", name, "rc", rc, round(time.time() - t), "s", flush=True)


def gctx(a):
    return ["env", "CPG_PROBE_FOLD_JOBS=5", "CPG_PROBE_THREADS=2", PY, "scripts/run_genomic_context_decodability.py", "fit", "--arm", a]


# 1) genomic context for Sei / Enformer (Enformer first: lighter; Sei last)
for a in NOW:
    step(f"gctx_{a}", gctx(a))
    if a.startswith("sei"):  # bioval for the Sei latent arm (the driver-1 bioval jobs failed the code-committed gate before the commit)
        step(f"bioval_{a}", ["env", "CPG_PROBE_FOLD_JOBS=5", "CPG_PROBE_THREADS=2", PY, "scripts/bioval_v2/run_evaluation.py", "--arm", a,
                             "--out-root", "outputs/bioval_v2_posthoc_foundation", "--threads", "8", *BV])

# 2) NTv3 arms, as stores appear
todo, deadline = list(NTV3), time.time() + 20 * 3600
while todo and time.time() < deadline:
    for a in list(todo):
        h5, js = R / f"{a}.h5", R / f"{a}.h5.json"
        if h5.exists() and js.exists():
            side = json.loads(js.read_text())
            yml = ROOT / "configs/posthoc/ntv3_arms.yaml"
            cur = yaml.safe_load(yml.read_text())["arms"] if yml.exists() else []
            if a not in {x["id"] for x in cur}:
                cur.append({"id": a, "role": "posthoc_comparator", "posthoc_comparator": True, "family": "sequence_to_function",
                            "store_h5": f"data/cache/representations/{a}.h5", "sha256": side["sha256"], "dim": int(side["native_dim"]),
                            "dtype": "float16",
                            "provenance": {"source": side.get("extraction_mode", ""), "supervision": side.get("supervision", ""),
                                           "locus_fit_scope": "external_pretrained", "patient_specific": False, "genome_build": "GRCh38"}})
                yml.write_text("# POST-HOC raw NTv3 arms (auto-written from store sidecars)\n" + yaml.safe_dump({"arms": cur}, sort_keys=False))
            step(f"meanbeta_{a}", [PY, "scripts/run_mean_beta_decodability.py", "fit", "--arm", a])
            step(f"bioval_{a}", ["env", "CPG_PROBE_FOLD_JOBS=5", "CPG_PROBE_THREADS=2", PY, "scripts/bioval_v2/run_evaluation.py", "--arm", a, "--out-root", "outputs/bioval_v2_posthoc_foundation",
                                 "--threads", "8", *BV])
            step(f"ewas_{a}", [PY, "scripts/ewas_v3/posthoc_foundation.py", "--arm", a, "--workers", "4"])
            step(f"gctx_{a}", gctx(a))
            todo.remove(a)
    if todo:
        time.sleep(600)
for a in todo:
    res[f"ntv3_{a}"] = "store not ready before deadline"

# 3) analyses (wait for the main driver to finish its Sei jobs first)
while not (L / "STATUS.md").exists() and time.time() < deadline + 8 * 3600:
    time.sleep(600)
step("analyze_mean_beta_final", [PY, "scripts/run_mean_beta_decodability.py", "analyze"])
step("analyze_gctx", [PY, "scripts/run_genomic_context_decodability.py", "analyze"])
(L / "STATUS_followup.md").write_text("# CPU follow-up status\n\n" + "\n".join(f"- {k}: {v}" for k, v in res.items()) + "\n")
print("FOLLOWUP_DONE", flush=True)
