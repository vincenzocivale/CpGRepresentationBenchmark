#!/usr/bin/env python3
"""Coordinate + window-rule + store-consistency audit for the NTv3 stores (GPU only for --compare-centered).

  flock /data2/home/vcivale/.gpu_extract.lock python scripts/audit_ntv3_post_coordinates.py --n 600 --store data/cache/representations/ntv3_post_latent_native.h5 \
      --functional-store data/cache/representations/ntv3_post_functional_native.h5 --compare-centered 30
Checks: CpG motif at registry pos (1-based cytosine), tiled-vs-centred (each CpG at the centre of its own window) cosine of the store row,
and head-equivalence (functional store row == bigwig head applied to the latent forward == model.forward bigwig_tracks_logits)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.representations import ntv3_post as N

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"


def rows_of(h, cpg):
    ids = h["cpg_idx"][:]
    o = np.argsort(ids)
    return o[np.searchsorted(ids[o], cpg)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--out", default="outputs/representation_audit/ntv3_post_coord_audit.json")
    p.add_argument("--store")
    p.add_argument("--functional-store")
    p.add_argument("--variant", default="post")
    p.add_argument("--compare-centered", type=int, default=0)
    a = p.parse_args()
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
    s = reg.sample(a.n, random_state=2026).reset_index(drop=True)
    cg = 0
    for c, p1 in zip(s.chr, s.pos):
        sq = str(fa[c][p1 - 2 : p1 + 1])
        cg += (sq[1] == "C" and sq[2] == "G") or (sq[0] == "C" and sq[1] == "G")
    res = {"n": a.n, "fasta": FASTA, "genome_build": "GRCh38 (GCA_000001405.15 no_alt_analysis_set); NTv3 human head = hg38",
           "cpg_motif_at_pos": int(cg), "motif_fraction": cg / a.n, "window": N.WINDOW, "read_region_bp": N.center_len(), "margin_bp": N.margin()}
    res["pass"] = bool(res["motif_fraction"] > 0.99)
    if a.compare_centered and a.store:
        fn, _ = N.load_model(a.variant, "cuda")
        sub = s.iloc[: a.compare_centered]
        cos, cosf, hdiff = [], [], []
        with h5py.File(a.store) as h:
            rl = rows_of(h, sub.cpg_idx.to_numpy())
            tl = np.stack([h["embedding"][int(i)] for i in rl]).astype(np.float32)
        tf = None
        if a.functional_store:
            with h5py.File(a.functional_store) as hf:
                tf = np.stack([hf["embedding"][int(i)] for i in rows_of(hf, sub.cpg_idx.to_numpy())]).astype(np.float32)
        for k, (c, p1) in enumerate(zip(sub.chr, sub.pos)):
            start = p1 - 1 - N.WINDOW // 2  # CpG at the exact window centre (input index WINDOW//2)
            tok, _ = N.fetch_tokens(fa, c, start, N.WINDOW)
            lat, fun = fn(tok[None], [np.array([N.WINDOW // 2])])
            cos.append(float(lat[0] @ tl[k] / (np.linalg.norm(lat[0]) * np.linalg.norm(tl[k]))))
            if tf is not None and fun is not None:
                cosf.append(float(fun[0] @ tf[k] / (np.linalg.norm(fun[0]) * np.linalg.norm(tf[k]) + 1e-12)))
        res["tiled_vs_centered_latent_cosine"] = {"n": len(cos), "mean": float(np.mean(cos)), "min": float(np.min(cos))}
        if cosf:
            res["tiled_vs_centered_functional_cosine"] = {"n": len(cosf), "mean": float(np.mean(cosf)), "min": float(np.min(cosf))}
        if a.variant == "post":  # head equivalence: model.forward bigwig_tracks_logits at the centre vs head(latent)
            import torch
            m = fn.model
            c, p1 = sub.chr.iloc[0], int(sub.pos.iloc[0])
            tok, _ = N.fetch_tokens(fa, c, p1 - 1 - N.WINDOW // 2, N.WINDOW)
            sid = m.encode_species(["human"]).cuda()
            with torch.no_grad():
                o = m(input_ids=torch.from_numpy(tok[None].astype(np.int64)).cuda(), species_ids=sid)
            full = o.bigwig_tracks_logits[0, N.center_len() // 2].float().cpu().numpy()  # cropped centre index of the CpG
            _, fun = fn(tok[None], [np.array([N.WINDOW // 2])])
            res["head_equivalence_max_abs_diff"] = float(np.abs(full - fun[0]).max())
            res["bigwig_output_shape"] = list(o.bigwig_tracks_logits.shape)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
