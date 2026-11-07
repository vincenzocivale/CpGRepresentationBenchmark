#!/usr/bin/env python3
"""Random coordinate audit of the registry against the hg38 FASTA used by the Enformer extractor (+ optional tiled-vs-centred check)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.representations import enformer as E

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--out", default="outputs/representation_audit/enformer_coord_audit.json")
    p.add_argument("--stores", nargs="*", default=[])
    p.add_argument("--compare-centered", type=int, default=0, help="n CpGs: cosine between tiled store row and per-CpG centred window (GPU)")
    a = p.parse_args()
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
    s = reg.sample(a.n, random_state=2026).reset_index(drop=True)
    res = {"n": a.n, "fasta": FASTA, "genome_build": "GRCh38 (GCA_000001405.15 no_alt_analysis_set)", "chrom_names_in_fasta": bool(all(c in fa for c in s.chr.unique()))}
    c_at, g_at, cg_at, cg_m1, cg_p1, in_range = 0, 0, 0, 0, 0, 0
    for c, p1 in zip(s.chr, s.pos):
        L = len(fa[c])
        in_range += int(1 <= p1 <= L - 1)
        sq = str(fa[c][p1 - 2 : p1 + 1])  # bases at pos-1, pos, pos+1 (1-based) = 0-based [p1-2, p1+1)
        prev, base, nxt = sq[0], sq[1], sq[2]
        c_at += base == "C"; g_at += base == "G"
        cg_at += (base == "C" and nxt == "G") or (base == "G" and prev == "C")
        # shifted alternatives (off-by-one detection)
        cg_p1 += (nxt == "C" and str(fa[c][p1 + 1 : p1 + 2]) == "G")
        cg_m1 += (prev == "C" and base == "G")  # base G preceded by C = minus-strand cytosine at pos
    res.update(in_range=in_range, base_is_C=int(c_at), base_is_G=int(g_at), cpg_motif_at_pos=int(cg_at),
               cpg_motif_shifted_plus1_only=int(cg_p1), minus_strand_cytosine_G_after_C=int(cg_m1),
               motif_fraction=cg_at / a.n, sequence_window_length_ok=all(len(E.fetch_window(fa, c, E.window_start(int(E.tile_of(np.array([p1]))[0])))[0]) == E.SEQ_LEN for c, p1 in zip(s.chr[:50], s.pos[:50])),
               note="registry pos = 1-based cytosine; a pass means motif fraction ~1 and no build/offset mismatch (random sequence would give ~0.0x)")
    res["pass"] = bool(res["motif_fraction"] > 0.99 and in_range == a.n and res["chrom_names_in_fasta"])
    if a.compare_centered and a.stores:
        import h5py
        fn, _ = E.load_model("cuda")
        with h5py.File(a.stores[0]) as h:
            ids = h["cpg_idx"][:]
            sub = s.iloc[: a.compare_centered]
            rows = np.searchsorted(np.argsort(ids), 0)  # placeholder to keep linters quiet
            order = np.argsort(ids)
            pos_in = order[np.searchsorted(ids[order], sub.cpg_idx.to_numpy())]
            tiled = np.stack([h["embedding"][int(i)] for i in pos_in]).astype(np.float32)
        cos = []
        for k, (c, p1) in enumerate(zip(sub.chr, sub.pos)):
            idx, _ = E.fetch_window(fa, c, E.centered_window_start(int(p1)))
            lat, _f = fn(E.one_hot(idx)[None], [np.array([768 - E.TILE_OFFSET_BINS])])  # output bin 448
            v = lat[0]
            cos.append(float(v @ tiled[k] / (np.linalg.norm(v) * np.linalg.norm(tiled[k]))))
        res["tiled_vs_centered_latent_cosine"] = {"n": len(cos), "mean": float(np.mean(cos)), "min": float(np.min(cos))}
        del rows
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
