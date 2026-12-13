#!/usr/bin/env python3
"""Mean-beta decodability runner. Usage: build-target | fit --arm ID | analyze. Outputs: outputs/mean_beta_decodability_v1/."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark import mean_beta_decodability as M
from cpg_repr_benchmark.bioval_v2_launch.embedding_eval import ArmSpec, EmbeddingStore, load_arm_specs
OUT = ROOT / os.environ.get("MBD_OUT", "outputs/mean_beta_decodability_v1")  # R58: a new folder (2025 results are linked in, never rewritten)
TARGET = OUT / "target_train_mean_beta.npz"
EXISTING = ("regulatory_histone_dnase_v1", "cpgpt_large_locus", "deepcpg_dna_locus", "alphagenome_locus", "regulatory_raw2492")
YAMLS = ("configs/posthoc/foundation_arms.yaml", "configs/posthoc/ntv3_arms.yaml")
REF = "regulatory_histone_dnase_v1"


def spec(arm):
    for y in YAMLS:
        p = ROOT / y
        if p.exists():
            for a in yaml.safe_load(p.read_text())["arms"]:
                if a["id"] == arm:
                    return ArmSpec(arm, arm, a["store_h5"], a["sha256"], int(a["dim"]), str(a["dtype"]))
    return load_arm_specs(ROOT, (arm,))[arm]


def loci():
    d = pd.read_parquet(ROOT / "outputs/encode_atlas_v1/loci.parquet", columns=["cpg_idx", "chr"]).sort_values("cpg_idx")
    return d.cpg_idx.to_numpy(np.int64), d.chr.astype(str).to_numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--arm"); ap.add_argument("--n-sub", type=int, default=0)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build-target":
        print(M.build_target(ROOT / "data/methylation/tcga_array_official_full.h5", ROOT / "outputs/encode_atlas_v1/patients.npz", TARGET))
    elif a.cmd == "fit":
        ids, chrom = loci(); y = M.align_target(TARGET, ids); ok = np.isfinite(y)
        ids, chrom, y = ids[ok], chrom[ok], y[ok]
        if a.n_sub:  # timing mode only
            s = np.sort(np.random.default_rng(0).choice(len(ids), a.n_sub, replace=False)); ids, chrom, y = ids[s], chrom[s], y[s]
        st = EmbeddingStore(spec(a.arm), ROOT)
        rows = st.rows_for(ids); assert np.array_equal(st.ids[rows], ids), "cpg_idx misalignment"
        t = time.time(); X = st.load(ids); print(a.arm, X.shape, "loaded", round(time.time() - t), "s", flush=True)
        fold = M.folds_for(chrom); t = time.time()
        pred, alpha = M.probe_arm(X, y, fold); el = time.time() - t
        print("probe time", round(el), "s", flush=True)
        if a.n_sub: return
        res, _ = M.summarize(y, pred, chrom)
        res.update(arm=a.arm, n_loci=int(len(y)), dim=X.shape[1], probe_seconds=el, alpha_per_fold=alpha.tolist())
        np.savez_compressed(OUT / f"oof_{a.arm}.npz", cpg_idx=ids, oof=pred.astype(np.float32))
        (OUT / f"result_{a.arm}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
    elif a.cmd == "analyze":
        ids, chrom = loci(); y = M.align_target(TARGET, ids); ok = np.isfinite(y); ids, chrom, y = ids[ok], chrom[ok], y[ok]
        bb = M.BlockBootstrap(np.array(sorted(M.CHROMS)), 1000, 17); blk = M.block_index(chrom, bb.names)
        R, reps, preds = [], {}, {}
        for f in sorted(OUT.glob("result_*.json")):
            r = json.loads(f.read_text()); R.append(r)
            z = np.load(OUT / f"oof_{r['arm']}.npz"); assert np.array_equal(z["cpg_idx"], ids)
            preds[r["arm"]] = z["oof"]; sc = M.Scorer(y, z["oof"]); reps[r["arm"]] = bb.replicates(sc.fn("r2"), blk)
        df = pd.DataFrame(R).drop(columns=["alpha_per_fold"]).sort_values("r2", ascending=False)
        df.to_csv(OUT / "results.csv", index=False); (OUT / "results.json").write_text(json.dumps(R, indent=1))
        C = []
        for x in reps:
            for z in reps:
                if x != z and z in ("regulatory_histone_dnase_v1", "regulatory_raw2492", "alphagenome_locus", "cpgpt_large_locus", "deepcpg_dna_locus"):
                    px = next(r["r2"] for r in R if r["arm"] == x); pz = next(r["r2"] for r in R if r["arm"] == z)
                    C.append(dict(contrast=f"{x} - {z}", metric="R2", **M.contrast(px, reps[x], pz, reps[z])))
        pd.DataFrame(C).to_csv(OUT / "paired_contrasts_r2.csv", index=False)
        print(df[["arm", "n_loci", "dim", "r2", "r2_ci_lo", "r2_ci_hi", "pearson", "spearman", "mse"]].to_string())


main()
