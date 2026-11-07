#!/usr/bin/env python3
"""Build the B1/B2 baseline representation stores under data/cache/representations/b1b2/ (no methylation values are read).

  b1       constant, lookup_index, annotations, kmer4
  gauss    fixed Gaussian vectors at --dims
  proj     random projection + train-loci-only PCA of the given source arms to --dims
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from cpg_repr_benchmark.data.methylation import read_axis
from cpg_repr_benchmark.representations import baselines as B

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/cache/representations/b1b2"
REP = ROOT / "data/cache/representations"
MATRIX = ROOT / "data/methylation/tcga_array_official_full.h5"
COV = ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet"
DENSE = ROOT / "data/derived/functional_annotations/reference_functional_features_tcga_array_all_v1_cpgidx_fixed.h5"
REGISTRY = ROOT / "data/cpg/registries/array_cpg_map.parquet"
FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
LOCI = ROOT / "outputs/encode_atlas_v1/loci_seen.npz"
SOURCES = {
    "regulatory_raw2492": "regulatory_histone_dnase__raw2492.h5",
    "enformer_latent_native": "enformer_latent_native.h5",
    "sei_latent_native": "sei_latent_native.h5",
    "alphagenome_locus": "alphagenome_locus.h5",
    "cpgpt_large_locus": "cpgpt_locus_large.h5",
    "ntv3_post_latent_native": "ntv3_post_latent_native.h5",
    "ntv3_pre_latent_native": "ntv3_pre_latent_native.h5",
}
SEED = 20261011  # fixed generator seed for Gaussian vectors and random projections (shared by training seeds 17/42/97)
WINDOW = 500


def ids():
    return read_axis(MATRIX)[0]


def cmd_b1(a):
    cpg = ids()
    meta = {"patient_specific": False, "supervision": "none"}
    for name, emb, extra in [
        ("b1_constant", B.constant_embedding(cpg), {"source": "constant 1.0 (no locus information)"}),
        ("b1_lookup_index", B.lookup_index_embedding(cpg), {"source": "row index for the learnable per-locus lookup table"}),
    ]:
        if (OUT / f"{name}.h5").exists() and not a.force:
            continue
        print(B.write_store(OUT / f"{name}.h5", cpg, emb, {**meta, **extra, "name": name},
                            dtype=np.float32 if name == "b1_lookup_index" else np.float16))
    if a.force or not (OUT / "b1_annotations.h5").exists():
        cov = pd.read_parquet(COV).set_index("cpg_idx")
        with h5py.File(DENSE, "r") as h:
            dids, dense = h["cpg_idx"][:], h["dense"][:, 4:8].astype(np.float32)
        order = np.argsort(dids)
        gene = dense[order[np.searchsorted(dids[order], cpg)]]
        emb = B.annotation_embedding(cpg, cov, gene)
        print(B.write_store(OUT / "b1_annotations.h5", cpg, emb, {**meta, "name": "b1_annotations", "source":
              "CpG context (island/shore/shelf/open_sea) + gene region (promoter/exon/intron/intergenic, GENCODE v50) one-hot, "
              "TSS distance, GC content, CpG density (data/derived/bioval_v2/covariates, functional dense cols 4-7)"}))
    if a.force or not (OUT / "b1_kmer4.h5").exists():
        from pyfaidx import Fasta

        reg = pd.read_parquet(REGISTRY, columns=["cpg_idx", "chr", "pos"]).set_index("cpg_idx").reindex(cpg)
        fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
        emb = np.zeros((len(cpg), 4**4), dtype=np.float32)
        for s in range(0, len(cpg), 20000):
            seqs = []
            for c, p in zip(reg["chr"].iloc[s : s + 20000], reg["pos"].iloc[s : s + 20000]):
                p0 = int(p) - 1  # 1-based cytosine -> 0-based
                seqs.append(str(fa[c][max(p0 - WINDOW, 0) : p0 + WINDOW + 1]))
            emb[s : s + len(seqs)] = B.kmer_frequencies(seqs, 4)
            print("kmer", s, flush=True)
        print(B.write_store(OUT / "b1_kmer4.h5", cpg, emb, {**meta, "name": "b1_kmer4", "source":
              f"GRCh38 no_alt analysis set, +-{WINDOW} bp window around the cytosine, overlapping 4-mer frequencies (forward strand)"}))


def cmd_gauss(a):
    cpg = ids()
    for d in a.dims:
        path = OUT / f"b2_gauss_d{d}.h5"
        if path.exists() and not a.force:
            continue
        print(B.write_store(path, cpg, B.gaussian_embedding(len(cpg), d, SEED), {"name": f"b2_gauss_d{d}", "seed": SEED,
              "source": "fixed i.i.d. N(0,1) vectors"}))


def cmd_proj(a):
    cpg = ids()
    train_cpg = np.load(LOCI)["train_cpg_idx"]
    for src in a.sources:
        with h5py.File(REP / SOURCES[src], "r") as h:
            sid = h["cpg_idx"][:]
            X = h["embedding"]
            order = np.argsort(sid)
            rows = order[np.searchsorted(sid[order], cpg)]  # matrix order -> store rows
            assert (sid[rows] == cpg).all()
            D = X.shape[1]
            emb = _Streamed(X, rows)
            pca_cache = {}
            for d in a.dims:
                if "rp" in a.methods:
                    path = OUT / f"b2_{src}_rp{d}.h5"
                    if a.force or not path.exists():
                        print(B.write_store(path, cpg, B.random_projection(emb, d, SEED), {"name": f"b2_{src}_rp{d}", "source_arm": src,
                              "method": "fixed Gaussian random projection", "seed": SEED, "source_dim": D}))
                if "pca" in a.methods and d < D:
                    path = OUT / f"b2_{src}_pca{d}.h5"
                    if a.force or not path.exists():
                        fit_idx = np.flatnonzero(np.isin(cpg, train_cpg))
                        if "fit" not in pca_cache:  # one fit with the largest needed d; components are nested
                            dmax = max(x for x in a.dims if x < D)
                            pca_cache["fit"] = B.pca_fit(emb, fit_idx, dmax, device=a.device)
                        mean, V, ev = pca_cache["fit"]
                        V, ev = V[:, :d], ev[:d]
                        print(B.write_store(path, cpg, B.pca_transform(emb, mean, V), {"name": f"b2_{src}_pca{d}", "source_arm": src,
                              "method": "PCA fit on protocol train loci only", "n_fit_loci": len(fit_idx), "source_dim": D,
                              "top_d_eigenvalue_sum": float(ev.sum())}))


class _Streamed:
    """Row-ordered view of an h5 embedding in matrix order (chunked reads); supports [slice] and [index array]."""

    def __init__(self, ds, rows):
        self.ds, self.rows = ds, np.asarray(rows)
        self.shape = (len(rows), ds.shape[1])

    def __getitem__(self, key):
        r = self.rows[key]
        o = np.argsort(r, kind="stable")
        out = np.empty((len(r), self.shape[1]), dtype=np.float16)
        if len(r):
            out[o] = self.ds[r[o]]
        return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for n, f in [("b1", cmd_b1), ("gauss", cmd_gauss), ("proj", cmd_proj)]:
        s = sub.add_parser(n)
        s.add_argument("--force", action="store_true")
        if n != "b1":
            s.add_argument("--dims", type=int, nargs="+", default=[128])
        if n == "proj":
            s.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
            s.add_argument("--methods", nargs="+", default=["rp", "pca"], choices=["rp", "pca"])
            s.add_argument("--device", default="cuda")
        s.set_defaults(fn=f)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
