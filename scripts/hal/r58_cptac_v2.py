#!/usr/bin/env python3
"""R58 item 1: CPTAC-3 EPIC-only CpGs (R45/R56 protocol) for the NTv3 2026 arms (ntv3_v2_pre, ntv3_v2_post), seed 17 only.

Thin wrapper over r45_cptac_eval.py (same functions, nothing re-implemented): arms, seeds, manifest, embedding files and output folder are swapped before the
subcommands run. Frozen readers = the seed-17 runs of the R55 reader freeze (configs/experiments/test_ntv3_v2_v1/freeze_manifest.json; the CPTAC data are external,
no TCGA test patient is read: check-tcga / accept use TCGA validation patients only).
Needs the 2026 representations of the 65,000 R45 loci in data/derived/r58_emb/<arm>.h5 (build_ntv3_post_embedding.py --registry data/derived/r45_loci/r45_loci_all.parquet, GPU).
Subcommands (all CPU-capable; --device cpu):
  link        symlink the arm-independent files of the 2025 run (cptac_common.npz = the same prior/eval split, comparator probe + infer files) into the new folder
  check-tcga  input-path check on TCGA validation patients (reader input path reproduces the stored validation predictions)
  accept      5,000 control loci: 2026 EPIC-run embeddings vs the main 2026 stores (cosine, probe r, reader r)
  probe       ridge probe embedding -> TCGA train mean beta, predicted for the EPIC-only loci (global/probe prior start)
  infer       frozen reader deltas on CPTAC eval samples
  analyze     MSE + CIs (samples x 1-Mb blocks), skill, per-CpG r (mac_pcc), per-tissue, contrasts vs CpGPT / 2025 arms (seed 17 for every arm)
Env R58_EMB / R58_OUT override the embedding folder / output folder (dummy wiring tests).
  python scripts/hal/r58_cptac_v2.py link; ... check-tcga --device cpu; accept --device cpu; probe; infer --device cpu; analyze --arms ntv3_v2_pre ntv3_v2_post ntv3_pre_latent_native ntv3_post_latent_native cpgpt_large_locus
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r45_cptac_eval as M  # noqa: E402
import r58_ms  # noqa: E402  (R58_MS=1: seeds 17/42/97 of the frozen TCGA readers, as the 2025 arms; outputs in outputs/paper_r58_cptac_v1_ms)

V2 = {"ntv3_v2_pre": "NTv3-pre 2026", "ntv3_v2_post": "NTv3-post 2026"}
OLD = M.OUT
COMPARATORS = ["ntv3_pre_latent_native", "ntv3_post_latent_native", "cpgpt_large_locus", "alphagenome_locus", "enformer_latent_native", "sei_latent_native",
               "deepcpg_dna_locus", "caduceus_ph_locus", "regulatory_raw2492"]
MAN = M.ROOT / "configs/experiments/test_ntv3_v2_v1/freeze_manifest.json"

M.ARMS = list(V2); M.LABEL.update(V2); M.SEEDS = list(r58_ms.SEEDS)
M.OUT = M.ROOT / os.environ.get("R58_OUT", "outputs/paper_r58_cptac_v1_ms" if r58_ms.MS else "outputs/paper_r58_cptac_v1")
OLD58 = M.ROOT / "outputs/paper_r58_cptac_v1"   # seed-17 products of the 2026 arms (probe, deltas), linked into the multi-seed folder
M.NEW_H5 = {a: M.D / os.environ.get("R58_EMB", "r58_emb") / f"{a}.h5" for a in V2}
M.runs = lambda: {f"{a}__seed{s}": {"run_dir": str(d.relative_to(M.ROOT))} for (a, s), d in r58_ms.v2_runs(M.ROOT).items()}   # v2 readers only (global prior is the same for every arm: same train patients)
M.PAIRS_EXTRA += [("ntv3_v2_post", "cpgpt_large_locus", "NTv3-post 2026 vs CpGPT"), ("ntv3_v2_pre", "cpgpt_large_locus", "NTv3-pre 2026 vs CpGPT"),
                  ("ntv3_v2_post", "ntv3_v2_pre", "NTv3-post vs NTv3-pre 2026"), ("ntv3_v2_post", "ntv3_post_latent_native", "NTv3-post 2026 vs 2025"),
                  ("ntv3_v2_pre", "ntv3_pre_latent_native", "NTv3-pre 2026 vs 2025")]


def _global_logit():
    e = json.loads((M.run_dir("ntv3_v2_pre", 17) / "experiment.json").read_text())
    return float(M.beta_to_logit(np.array([e["global_train_beta_prior"]]), M.EPS)[0])


M.global_logit = _global_logit


def cmd_link(a):
    M.OUT.mkdir(parents=True, exist_ok=True)
    links = [(OLD / "cptac_common.npz", M.OUT / "cptac_common.npz")]
    for c in COMPARATORS:
        links += [(OLD / f"probe_{c}.npz", M.OUT / f"probe_{c}.npz"), (OLD / "infer" / c, M.OUT / "infer" / c)]
    (M.OUT / "infer").mkdir(exist_ok=True)
    if r58_ms.MS and M.OUT != OLD58:   # per-file links: new seeds are written next to the seed-17 deltas, never into the seed-17 folder
        for arm in V2:
            (M.OUT / "infer" / arm).mkdir(parents=True, exist_ok=True)
            links += [(OLD58 / f"probe_{arm}.npz", M.OUT / f"probe_{arm}.npz"), (OLD58 / "infer" / arm / "seed_17.npz", M.OUT / "infer" / arm / "seed_17.npz")]
    for src, dst in links:
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    z = np.load(M.OUT / "cptac_common.npz")
    mine = _global_logit()
    assert abs(float(z["global_logit"]) - mine) < 1e-9, ("global prior of the 2026 readers differs from the 2025 CPTAC common file", float(z["global_logit"]), mine)
    print("linked", sum(1 for _, d in links if d.exists()), "of", len(links), "files; global logit identical", mine)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("link", cmd_link), ("check-tcga", M.cmd_check_tcga), ("accept", M.cmd_accept), ("probe", M.cmd_probe), ("infer", M.cmd_infer), ("analyze", M.cmd_analyze)):
        p = sub.add_parser(n); p.add_argument("--arms", nargs="*", default=M.ARMS); p.add_argument("--device", default="cuda"); p.add_argument("--n", type=int, default=918)
        p.add_argument("--replicates", type=int, default=2000); p.add_argument("--seed", type=int, default=17); p.set_defaults(fn=f)
    a = ap.parse_args(); torch.set_num_threads(4); a.fn(a)
