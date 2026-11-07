#!/usr/bin/env python3
"""B4: extract the CpG-locus representation from a continued-training backbone (identical protocol for every arm).

  python scripts/b4_extract_backbone.py --name b4_B_bs101 --ckpt outputs/b4_training_objective/backbones/B_s101/backbone.pt
Protocol (same as the frozen ntv3 stores except numerics): final deconv-tower embedding (1536-d), 65,536 bp window, greedy-packed
24,576 bp read region, 1 bp at the cytosine, forward strand only, bf16 compute (cfg compute dtypes) -> float16 HDF5.
--original (no --ckpt): the untouched NTv3-pre weights, for numerics checks against ntv3_pre_latent_native.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import h5py
import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta

sys.path.insert(0, "scripts")
from b4_train_backbone import FASTA, load_backbone  # noqa: E402

from cpg_repr_benchmark.representations.ntv3_post import extract_locus_representation  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-windows", type=int, default=2)
    ap.add_argument("--supervision", default="b4 continued training")
    ap.add_argument("--out-dir", default="data/cache/representations")
    a = ap.parse_args()
    model = load_backbone("cuda", False).eval()
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu")
        miss, unexp = model.load_state_dict(sd, strict=False)
        bad = [k for k in [*miss, *unexp] if not k.endswith(("cos_cached", "sin_cached"))]  # non-persistent rotary caches only
        assert not bad, bad[:5]
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def fn(tokens, rows):
        e = model.core(input_ids=torch.from_numpy(tokens.astype(np.int64)).cuda())["embeddings_deconv_7"].permute(0, 2, 1)
        lat = torch.cat([e[i, torch.as_tensor(r, device="cuda")] for i, r in enumerate(rows)], 0)
        return lat.float().cpu().numpy(), None

    reg = pd.read_parquet("data/cpg/registries/array_cpg_map.parquet", columns=["cpg_idx", "chr", "pos"])
    if a.limit:
        reg = reg.sample(a.limit, random_state=0)
    fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
    out = f"{a.out_dir}/{a.name}.h5"
    info = {"checkpoint": a.ckpt or "InstaDeepAI/NTv3_650M_pre", "inference_dtype": "bf16 compute (cfg), fp32 weights"}
    s = extract_locus_representation(reg, fa, dict(variant="pre", output_latent=out, window=65536, batch_windows=a.batch_windows,
                                                   model=(fn, info), log=lambda m: print(m, flush=True)))
    with h5py.File(out, "r+") as h:
        h.attrs["representation"] = a.name
        h.attrs["supervision"] = a.supervision
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    meta = json.loads(open(out + ".json").read())
    meta.update(representation=a.name, supervision=a.supervision, sha256=sha, source=f"B4 {a.name}: {a.ckpt or 'original NTv3-pre'} final deconv embedding",
                locus_fit_scope="b4_heldout_chr8_chr9")
    open(out + ".json", "w").write(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in s.items() if "sha" in k or k.startswith("n_")}), sha)


if __name__ == "__main__":
    main()
