#!/usr/bin/env python3
"""Build raw NTv3 locus stores from the hg38 reference (no SVD/PCA); see representations/ntv3_post.py.

  post (latent 1536-d + functional 7362-d):
    flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_ntv3_post_embedding.py --variant post \
        --out-prefix data/cache/representations/ntv3_post
      -> ntv3_post_latent_native.h5, ntv3_post_functional_native.h5
  pre (latent only, within-family sensitivity arm):
    ... --variant pre --out-prefix data/cache/representations/ntv3_pre   -> ntv3_pre_latent_native.h5
  v2 (revised checkpoints, 1 Mb, 1024-d latent only; --out is the exact store path; --dry-run prints the plan, loads nothing):
    flock ... python scripts/build_ntv3_post_embedding.py --variant v2_post --out data/cache/representations/ntv3_v2_post_latent_1mb.h5 \
        --dtype float32 --min-free-mib 36000
  v2_post + predicted tracks (all 7,362 human tracks at the CpG rows, same pass; float16 n x 7362 + <store>.tracks.csv):
    ... --variant v2_post --out ..._latent_1mb.h5 --save-tracks --out-tracks data/cache/representations/ntv3_v2_post_tracks_1mb.h5 --dtype bfloat16
  Resume: rerun the same command; finished shards (every --shard-windows windows, <out>.parts/) are skipped. The final store is written
  only when all windows are done. --first-windows N: only the CpGs of the first N windows (smoke / timing; use another --out).
  --limit N: random N-CpG subset (smoke; use a different --out-prefix).  --effective-dims STORE: report non-constant dims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.representations.ntv3_post import (
    V2_WINDOW, WINDOW, center_len, extract_locus_representation, plan_windows, prepare_table, wait_for_free_gpu)

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"  # v1 arms: uppercase only
FASTA_V2 = "data/external/reference/hg38.fa"  # v2 arms: UCSC hg38, soft-masked (v2_post was trained on lowercase repeats; the analysis set above has none)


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
    p.add_argument("--variant", choices=["post", "pre", "v2_post", "v2_pre"], default="post")
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--fasta", default=None, help="default: hg38.fa (soft-masked) for v2, the NCBI analysis set for v1")
    p.add_argument("--out-prefix")
    p.add_argument("--out", help="v2 only: exact latent store path")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"], help="v2 only (autocast)")
    p.add_argument("--save-tracks", action="store_true", help="v2_post only: also write the 7,362 predicted tracks at the CpG rows to --out-tracks (float16, n x 7362)")
    p.add_argument("--out-tracks", help="with --save-tracks: exact tracks store path")
    p.add_argument("--min-free-mib", type=int, default=0, help="wait until this much GPU memory is free before loading the model")
    p.add_argument("--dry-run", action="store_true", help="print the window plan and outputs, load nothing")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dummy", action="store_true", help="v2: weight-free stand-in model (fixed random projection of the +-8 bp neighbourhood): checks FASTA, registry, "
                   "windows, shards and the CpG-motif audit end to end, and gives a fake store for wiring the downstream scripts. Never a result.")
    p.add_argument("--first-windows", type=int, default=None, help="v2: keep only the CpGs of the first N windows of the full plan")
    p.add_argument("--shard-windows", type=int, default=50, help="v2: windows per resume shard")
    p.add_argument("--window", type=int, default=None, help="default 65536 (v1) / 1048576 (v2)")
    p.add_argument("--batch-windows", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--effective-dims", nargs="*", default=None)
    a = p.parse_args()
    if a.effective_dims:
        print(json.dumps([effective_dims(s) for s in a.effective_dims], indent=2)); return
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    if a.limit:
        reg = reg.sample(a.limit, random_state=0)
    v2 = a.variant.startswith("v2_")
    a.fasta = a.fasta or (FASTA_V2 if a.variant.startswith("v2_") else FASTA)
    a.window = a.window or (V2_WINDOW if v2 else WINDOW)
    if a.first_windows:  # greedy packing is prefix-stable: the first N windows of the full table are the same windows
        t = prepare_table(reg)
        reg = t.iloc[: plan_windows(t["chr"].to_numpy(), t["pos"].to_numpy(np.int64), a.window)[a.first_windows - 1][1]]
    out = a.out if v2 else f"{a.out_prefix}_latent_native.h5"
    if v2 and (not a.out or a.batch_windows != 1):
        p.error("v2 needs --out and --batch-windows 1")
    if a.save_tracks and (a.variant != "v2_post" or not a.out_tracks):
        p.error("--save-tracks needs --variant v2_post and --out-tracks")
    if a.dry_run:
        t = prepare_table(reg)
        plan = plan_windows(t["chr"].to_numpy(), t["pos"].to_numpy(np.int64), a.window)
        print(json.dumps(dict(variant=a.variant, n_loci=len(t), window=a.window, n_windows=len(plan), read_region=center_len(a.window),
                              output=out, tracks_output=a.out_tracks if a.save_tracks else None, dtype=a.dtype, min_free_mib=a.min_free_mib, output_exists=Path(out).exists(),
                              finished_shards=len(list(Path(out + ".parts").glob("part_*.npz"))), n_shards=-(-len(plan) // a.shard_windows))))
        return
    if a.min_free_mib:
        wait_for_free_gpu(a.min_free_mib, log=lambda m: print(m, flush=True))
    # v2_post reads the soft-masked 16-symbol alphabet (lowercase kept); the others read uppercase
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=a.variant != "v2_post")
    if a.variant == "v2_post":  # an all-uppercase FASTA would silently feed the tracks model a distribution it never saw
        s = str(fa["chr1"][100_000_000:101_000_000])
        if sum(c.islower() for c in s) < 0.1 * len(s):
            raise SystemExit(f"{a.fasta} is not soft-masked (<10% lowercase in chr1:100-101 Mb): v2_post needs a soft-masked FASTA")
    if a.dummy:
        from cpg_repr_benchmark.representations.ntv3_post import V2_LATENT_DIM, dummy_model
        if not v2:
            p.error("--dummy is for the v2 variants")
    cfg = dict(variant=a.variant, output_latent=out, window=a.window, dtype=a.dtype, shard_windows=a.shard_windows, fasta_id=a.fasta,
               batch_windows=a.batch_windows, device=a.device, save_tracks=a.save_tracks, output_functional=a.out_tracks, **({"model": dummy_model(a.variant, V2_LATENT_DIM)} if a.dummy else {}), log=lambda m: print(m, flush=True))
    if a.variant == "post":
        cfg["output_functional"] = f"{a.out_prefix}_functional_native.h5"
    print(json.dumps(extract_locus_representation(reg, fa, cfg), indent=2, default=str))


if __name__ == "__main__":
    main()
