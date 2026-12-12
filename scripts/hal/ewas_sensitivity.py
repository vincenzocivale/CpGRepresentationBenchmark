#!/usr/bin/env python3
"""EWAS sensitivity planes for one post-hoc arm (written 2026-10-21; runs on dune, not part of the frozen benchmark outputs).

The registered main panel was run on the plane (P<1e-4, standard background) for every arm, and on three further planes for the
three original arms only. This script runs the three missing planes for an arm added later:
    sensitivity / main                 positives at P < 1e-7
    primary     / genomic_context_s1   backgrounds matched on genomic context
    sensitivity / genomic_context_s1   both
It is a sibling of scripts/ewas_v3/posthoc_foundation.py: same frozen pairs, probe contract (nested chromosome CV, L2-logistic),
bootstrap draws and contrasts against the frozen CpGPT / DeepCpG outputs of the same plane. Differences: plane loop, and the
probe runs with ONE BLAS thread per worker (the original used four; results can differ in the last floating-point digits).

  python scripts/hal/ewas_sensitivity.py --arm ntv3_post_latent_native --workers 4
Writes outputs/ewas_v3_posthoc_sensitivity/<arm>/{<threshold>/<design>/arms/..., posthoc_results.csv, posthoc_paired_contrasts.csv}.
Idempotent: finished endpoints and finished outer folds are resumed.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ewas_v3"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import threadpoolctl
import yaml

_orig_limits = threadpoolctl.threadpool_limits
threadpoolctl.threadpool_limits = lambda limits=None, **k: _orig_limits(limits=1, **k)  # run_endpoint hard-codes 4 threads

import run_experiments as R  # noqa: E402
from cpg_repr_benchmark.bioval_v2_launch.block_bootstrap import (  # noqa: E402
    BlockBootstrap, RankPlan, block_index, contrast, percentile_ci, weighted_auroc, weighted_mean)
from cpg_repr_benchmark.bioval_v2_launch.embedding_eval import ArmSpec, EmbeddingStore  # noqa: E402

PLANES = [("sensitivity", "main"), ("primary", "genomic_context_s1"), ("sensitivity", "genomic_context_s1")]
REFS = ("cpgpt_large_locus", "deepcpg_dna_locus")
FROZEN = ROOT / "outputs/ewas_v3/ewas-v3-main-panel-freeze-v1"
YAMLS = ("alphagenome_arm.yaml", "foundation_arms.yaml", "ntv3_arms.yaml", "dimcontrol_arms.yaml", "ntv3_v2_arms.yaml")


class _Rows:  # lazy row access (float16 -> float32), identical to the full-load path
    def __init__(self, store):
        self.s = store

    def __getitem__(self, rows):
        import h5py

        u, inv = np.unique(rows, return_inverse=True)
        with h5py.File(self.s.path, "r") as h:
            ds = h[self.s.emb_key]
            a = np.concatenate([np.asarray(ds[u[i:i + 20000]], dtype=np.float32) for i in range(0, len(u), 20000)])
        if not np.isfinite(a).all():
            raise RuntimeError("Non-finite store entries")
        return a[inv]


def _load_embedding(arm, spec):
    if arm not in R.CACHE:
        R.CACHE[arm] = (EmbeddingStore(ArmSpec(arm, arm, spec["store"], spec["sha256"], spec["dim"], spec["dtype"]), ROOT, verify_sha=False), None)
    st = R.CACHE[arm][0]
    return st, _Rows(st)


def registry():
    reg = {}
    for f in YAMLS:
        p = ROOT / "configs/posthoc" / f
        if p.exists():
            doc = yaml.safe_load(p.read_text())
            reg.update({a["id"]: a for a in doc["arms"]})
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="*", help="restrict to these tasks (smoke tests)")
    ap.add_argument("--planes", nargs="*", help="restrict to threshold/design, e.g. sensitivity/main")
    ap.add_argument("--out-root", default="outputs/ewas_v3_posthoc_sensitivity")
    a = ap.parse_args()
    reg = registry()
    ARM = a.arm
    spec = dict(store=reg[ARM]["store_h5"], sha256=reg[ARM]["sha256"], dim=int(reg[ARM]["dim"]), dtype=str(reg[ARM]["dtype"]))
    OUT = ROOT / a.out_root / ARM
    R.OUT = OUT
    R.load_embedding = _load_embedding
    planes = [tuple(x.split("/")) for x in a.planes] if a.planes else PLANES  # any plane may be requested (e.g. primary/main to validate the 1-thread run)

    m = yaml.safe_load((ROOT / "configs/ewas_v3/main_trait_panel.yaml").read_text())
    tasks = [t for t in m["main_tasks"] if not a.tasks or t["task"] in a.tasks]
    universe = pd.read_parquet(ROOT / "outputs/encode_atlas_v1/loci.parquet", columns=["cpg_idx"]).cpg_idx.to_numpy()
    st = EmbeddingStore(ArmSpec(ARM, ARM, spec["store"], spec["sha256"], spec["dim"], spec["dtype"]), ROOT)  # verifies sha256
    st.rows_for(universe)
    print(f"{ARM}: store verified, {len(universe)} loci covered", flush=True)

    bb = BlockBootstrap(np.array(sorted(f"chr{i}" for i in range(1, 23))), 1000, 17)
    draws = pd.read_csv(ROOT / "data/registry/ewas_v3/chromosome_bootstrap_multiplicities.csv").to_numpy(np.int64)
    assert np.array_equal(draws, bb.draws), "bootstrap draws differ from the frozen table"
    contract = m["evaluation_contract_from_ewas_v2"]["probe"]

    jobs = [(t["task"], thr, des, ARM, t["sets"][thr]["matching"][des]["path"], spec, contract) for thr, des in planes for t in tasks]
    jobs.sort(key=lambda j: -(ROOT / j[4]).stat().st_size)  # largest pair files first
    with concurrent.futures.ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for f in concurrent.futures.as_completed([pool.submit(R.run_endpoint, j) for j in jobs]):
            print(json.dumps(f.result()), flush=True)

    rows, cons = [], []
    for thr, des in planes:
        for t in tasks:
            name, s = t["task"], t["sets"][thr]
            e = json.loads((R.endpoint_dir(name, thr, des, ARM) / "endpoint.json").read_text())
            r = dict(category=t["category"], trait=t["trait"], task=name, source_analysis_id=t["source_analysis_id"], PMID=t["PMID"],
                     n_positive_universe=s["n_positive_universe"], n_matched=e["n_matched"], representation=ARM, threshold=thr,
                     matching_design=des, status=e["status"], n_nonconverged_fits=e.get("n_nonconverged_fits", 0), posthoc=True)
            if e["status"] == "complete":
                df = pd.read_parquet(R.endpoint_dir(name, thr, des, ARM) / "oof.parquet")
                n = len(df) // 2
                v, y = df.oof_score.to_numpy(), df.y.to_numpy().astype(bool)
                blk = block_index(df.chrom.to_numpy(), bb.names)
                plan = RankPlan(v)
                rep = bb.replicates(lambda w: weighted_auroc(plan, y, w), blk)
                ci = percentile_ci(rep)
                cc = percentile_ci(bb.replicates(lambda w: weighted_mean((v[:n] > v[n:]).astype(float), w), blk[:n]))
                r.update(AUROC=e["AUROC"], ci_lo=ci[0], ci_hi=ci[1], AUPRC=e["AUPRC"], matched_pair_concordance=e["matched_pair_concordance"],
                         concordance_ci_lo=cc[0], concordance_ci_hi=cc[1])
                for ref in REFS:  # paired contrast against the frozen outputs of the same plane (read-only)
                    fp = FROZEN / thr / des / "arms" / ref / name
                    if not (fp / "endpoint.json").exists():
                        continue
                    fe = json.loads((fp / "endpoint.json").read_text())
                    if fe["status"] != "complete" or fe["n_nonconverged_fits"] or e["n_nonconverged_fits"]:
                        cons.append(dict(task=name, threshold=thr, matching_design=des, contrast=f"{ARM} - {ref}", status="not_evaluable"))
                        continue
                    fd = pd.read_parquet(fp / "oof.parquet")
                    assert fd.drop(columns=["oof_score"]).equals(df.drop(columns=["oof_score"])), "pairs differ"
                    fplan = RankPlan(fd.oof_score.to_numpy())
                    frep = bb.replicates(lambda w: weighted_auroc(fplan, y, w), blk)
                    cons.append(dict(category=t["category"], trait=t["trait"], task=name, threshold=thr, matching_design=des,
                                     contrast=f"{ARM} - {ref}", metric="AUROC", status="complete", **contrast(e["AUROC"], rep, fe["AUROC"], frep)))
            rows.append(r)
    tag = "" if not a.planes else "__" + "_".join(x.replace("/", "-") for x in a.planes)
    pd.DataFrame(rows).to_csv(OUT / f"posthoc_results{tag}.csv", index=False)
    pd.DataFrame(cons).to_csv(OUT / f"posthoc_paired_contrasts{tag}.csv", index=False)
    (OUT / "README.md").write_text(f"POST-HOC sensitivity planes for {ARM}; frozen pairs/probe/draws, one BLAS thread per worker. Store sha256 {spec['sha256']}.\n")
    print("DONE", len(rows), "rows;", sum(r["status"] == "complete" for r in rows), "complete", flush=True)


if __name__ == "__main__":
    main()
