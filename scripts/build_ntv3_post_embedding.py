#!/usr/bin/env python3
"""Build raw NTv3 locus stores from the hg38 reference (no SVD/PCA); see representations/ntv3_post.py.

  post (latent 1536-d + functional 7362-d):
    flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_ntv3_post_embedding.py --variant post \
        --out-prefix data/cache/representations/ntv3_post
      -> ntv3_post_latent_native.h5, ntv3_post_functional_native.h5
  pre (latent only, within-family sensitivity arm):
    ... --variant pre --out-prefix data/cache/representations/ntv3_pre   -> ntv3_pre_latent_native.h5
  --limit N: random N-CpG subset (smoke; use a different --out-prefix).  --effective-dims STORE: report non-constant dims.
"""
from __future__ import annotations

import argparse
import json

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.representations.ntv3_post import WINDOW, extract_locus_representation

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"


def effective_dims(path: str, chunk: int = 8192) -> dict:
    with h5py.File(path) as h:
        E = h["embedding"]
        n, d = E.shape
        s = np.zeros(d); q = np.zeros(d)
        for i in range(0, n, chunk):
            x = E[i : i + chunk].astype(np.float64); s += x.sum(0); q += (x ** 2).sum(0)
    sd = np.sqrt(np.maximum(q / n - (s / n) ** 2, 0))
    return {"store": path, "n_loci": int(n), "native_dim": int(d), "dims_nonconstant_sd_gt_1e-6": int((sd > 1e-6).sum()),
            "dims_all_zero": int(((s == 0) & (q == 0)).sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["post", "pre"], default="post")
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--fasta", default=FASTA)
    p.add_argument("--out-prefix")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--batch-windows", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--effective-dims", nargs="*", default=None)
    a = p.parse_args()
    if a.effective_dims:
        print(json.dumps([effective_dims(s) for s in a.effective_dims], indent=2)); return
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    if a.limit:
        reg = reg.sample(a.limit, random_state=0)
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    cfg = dict(variant=a.variant, output_latent=f"{a.out_prefix}_latent_native.h5", window=a.window,
               batch_windows=a.batch_windows, device=a.device, log=lambda m: print(m, flush=True))
    if a.variant == "post":
        cfg["output_functional"] = f"{a.out_prefix}_functional_native.h5"
    print(json.dumps(extract_locus_representation(reg, fa, cfg), indent=2, default=str))


if __name__ == "__main__":
    main()
