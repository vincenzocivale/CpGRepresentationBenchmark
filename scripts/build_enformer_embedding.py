#!/usr/bin/env python3
"""Build Enformer locus stores (latent 3072-d, functional 5313-d) from the hg38 reference; see representations/enformer.py.

  flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_enformer_embedding.py \
      --out-prefix data/cache/representations/enformer
  --limit N for a random N-CpG subset (smoke test; output name should then be changed with --out-prefix).
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.representations.enformer import extract_locus_representation

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--fasta", default=FASTA)
    p.add_argument("--out-prefix", required=True, help="writes <prefix>_latent_native.h5 and <prefix>_functional_native.h5")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-windows", type=int, default=8)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    if a.limit:
        reg = reg.sample(a.limit, random_state=0)
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    cfg = dict(output_latent=f"{a.out_prefix}_latent_native.h5", output_functional=f"{a.out_prefix}_functional_native.h5",
               batch_windows=a.batch_windows, device=a.device, log=lambda m: print(m, flush=True))
    print(json.dumps(extract_locus_representation(reg, fa, cfg), indent=2, default=str))


if __name__ == "__main__":
    main()
