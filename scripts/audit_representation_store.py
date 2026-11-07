#!/usr/bin/env python3
"""Fairness audit of one representation store (read-only). Exit code 1 if any hard check fails.
  python scripts/audit_representation_store.py --store data/cache/representations/X.h5 [--registry ...parquet] [--fasta ...fa] [--n 500]
Checks: idx namespace/coverage vs registry, dtype, NaN/Inf, constant dims, metadata keys, FASTA CpG motif at registry chr/pos (1-based cytosine)."""
import argparse, hashlib, json, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

REQUIRED = {  # key -> accepted attr aliases (store attrs or <store>.json sidecar)
    "cpg_idx": ("cpg_idx",), "chromosome": ("chromosome", "chrom", "chr"), "coordinate": ("coordinate_convention", "coordinate"),
    "genome_build": ("reference_build", "genome_build"), "native_dim": ("native_dim", "embedding_dim"), "extraction_mode": ("extraction_mode", "representation_mode", "representation"),
    "checkpoint": ("checkpoint", "model_name", "checkpoint_id"), "source": ("source",), "context_length": ("context_length_bp", "window", "dna_wlen", "context_length"),
    "pooling": ("pooling", "pooling_method"), "orientation": ("orientation", "orientation_policy", "strand"), "dtype": ("dtype",),
    "missing_count": ("missing_count", "n_missing"), "hash": ("sha256", "hash", "store_sha256")}


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True); ap.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    ap.add_argument("--fasta", default="/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta")
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--hash", action="store_true")
    a = ap.parse_args()
    reg = pd.read_parquet(a.registry); res, fail = {}, []
    h = h5py.File(a.store, "r"); idx = h["cpg_idx"][:]; E = h["embedding"]; n, d = E.shape
    meta = {k: (v.item() if hasattr(v, "item") else v) for k, v in h.attrs.items()}
    side = Path(a.store + ".json")
    if side.exists():
        meta.update({k: v for k, v in json.loads(side.read_text()).items() if k not in meta})
    res["shape"], res["dtype"] = [int(n), int(d)], str(E.dtype)
    if str(h["cpg_idx"].dtype) != "int64" or E.dtype not in (np.float16, np.float32): fail.append("dtype: cpg_idx must be int64, embedding float16/32")
    if len(np.unique(idx)) != len(idx): fail.append("duplicate cpg_idx")
    miss = np.setdiff1d(reg.cpg_idx.to_numpy(), idx)
    res["coverage"] = 1 - len(miss) / len(reg); res["n_missing"] = int(len(miss)); res["n_extra_not_in_registry"] = int(len(np.setdiff1d(idx, reg.cpg_idx.to_numpy())))
    res["idx_order_equals_registry"] = bool(np.array_equal(idx, reg.cpg_idx.to_numpy()))
    if len(miss) or res["n_extra_not_in_registry"]: fail.append(f"idx namespace mismatch: {len(miss)} registry loci missing, {res['n_extra_not_in_registry']} extra")
    bad, mn, mx, zero = 0, np.full(d, np.inf), np.full(d, -np.inf), 0
    for s in range(0, n, 20000):
        x = E[s:s + 20000].astype(np.float32); bad += int((~np.isfinite(x)).sum()); zero += int((np.abs(x).sum(1) == 0).sum())
        mn, mx = np.minimum(mn, x.min(0)), np.maximum(mx, x.max(0))
    res.update(n_nonfinite=bad, n_all_zero_rows=zero, n_constant_dims=int((mx - mn <= 1e-8).sum()))
    if bad: fail.append(f"{bad} NaN/Inf values")
    res["missing_metadata"] = [k for k, al in REQUIRED.items() if k not in ("cpg_idx", "dtype") and not any(x in meta for x in al)]
    if res["missing_metadata"]: res["metadata_warning"] = "required keys absent (store attrs + sidecar json): " + ",".join(res["missing_metadata"])
    # FASTA motif check on a random sample (registry chr/pos are 1-based cytosine; CpG = C at pos then G at pos+1)
    from pyfaidx import Fasta
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    samp = reg.sample(min(a.n, len(reg)), random_state=a.seed); cpg = c_only = other = 0
    for c, p in zip(samp.chr, samp.pos):
        s = fa[c][p - 1:p + 1]
        if s == "CG": cpg += 1
        elif s[:1] == "C": c_only += 1
        else: other += 1
    res["fasta_check"] = {"n": len(samp), "CG_motif": cpg, "C_not_followed_by_G": c_only, "not_C": other, "fasta": a.fasta}
    if other > 0.01 * len(samp): fail.append(f"{other}/{len(samp)} sampled loci are not a cytosine in FASTA (1-based pos): coordinate/build/orientation problem")
    if a.hash: res["sha256"] = sha256(a.store)
    res["fail"] = fail; res["PASS"] = not fail
    print(json.dumps(res, indent=1, default=str)); sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
