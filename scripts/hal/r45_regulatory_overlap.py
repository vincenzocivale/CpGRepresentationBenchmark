#!/usr/bin/env python3
"""R45: ENCODE peak-overlap features (the 4,165 binary tracks of locus_features_v1; raw2492 = Histone ChIP-seq + DNase-seq rows) for any registry.

Same definition as the stored features: CpG cytosine = BED [pos-1, pos); track bit = 1 iff a peak of that ENCODE bed file overlaps it.
Output npz: cpg_idx, bits (np.packbits over the 4,165 catalog rows, axis 1), raw2492_cols (catalog row indices of the 2,492 raw2492 tracks).
Self-check: --validate-store compares the loci present in the stored CSR (data/derived/functional_annotations/...cpgidx_fixed.h5) bit by bit.

  python scripts/hal/r45_regulatory_overlap.py --registry data/derived/r45_loci/r45_loci_all.parquet --out data/derived/r45_loci/r45_regulatory_peaks.npz --workers 4
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import h5py, numpy as np, pandas as pd

SRC = Path("data/external/functional/locus_features_v1/regulatory")
STORE = "data/derived/functional_annotations/reference_functional_features_tcga_array_all_v1_cpgidx_fixed.h5"
G = {}


def one(t):
    """column of 0/1 for track t: peaks sorted by start, running max of ends handles nested/overlapping peaks."""
    p = pd.read_csv(SRC / "sources" / f"{G['acc'][t]}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"], dtype={"c": str}, comment="#")
    p = p[pd.to_numeric(p.s, errors="coerce").notna()].astype({"s": np.int64, "e": np.int64})  # a few ENCODE files carry a header/track line
    out = np.zeros(len(G["chr"]), np.uint8)
    for c, rows in G["by_chr"].items():
        q = p[p.c == c].sort_values("s")
        if q.empty:
            continue
        s, e = q.s.to_numpy(), np.maximum.accumulate(q.e.to_numpy())
        i = np.searchsorted(s, G["p0"][rows], side="right") - 1
        out[rows] = (i >= 0) & (e[np.maximum(i, 0)] > G["p0"][rows])
    return t, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--validate-store", action="store_true"); ap.add_argument("--limit-tracks", type=int, default=None)
    a = ap.parse_args()
    reg = pd.read_parquet(a.registry); cat = pd.read_csv(SRC / "track_contract.tsv", sep="\t", usecols=["file_accession", "encode_assay"])
    n_t = a.limit_tracks or len(cat)
    G.update(acc=cat.file_accession.tolist(), chr=reg.chr.to_numpy(), p0=reg.pos.to_numpy() - 1, by_chr={c: np.flatnonzero(reg.chr.to_numpy() == c) for c in reg.chr.unique()})
    X = np.zeros((len(reg), len(cat)), np.uint8)
    with Pool(a.workers) as pool:
        for k, (t, col) in enumerate(pool.imap_unordered(one, range(n_t)), 1):
            X[:, t] = col
            if k % 100 == 0 or k == n_t:
                print(f"track {k}/{n_t}", flush=True)
    raw = np.flatnonzero(cat.encode_assay.isin(["Histone ChIP-seq", "DNase-seq"]).to_numpy()); assert len(raw) == 2492
    np.savez_compressed(a.out, cpg_idx=reg.cpg_idx.to_numpy(), bits=np.packbits(X, axis=1), raw2492_cols=raw, n_tracks=len(cat))
    if a.validate_store:
        with h5py.File(STORE) as h:
            idx = h["cpg_idx"][:]; pos = pd.Series(np.arange(len(idx)), idx)
            hit = np.flatnonzero(reg.cpg_idx.isin(idx).to_numpy()); ip, ix = h["track_indptr"][:], h["track_indices"]
            bad = 0
            for r in hit:
                j = pos[reg.cpg_idx.iloc[r]]; ref = np.zeros(len(cat), np.uint8); ref[ix[ip[j]:ip[j + 1]]] = 1
                bad += int((ref[:n_t] != X[r, :n_t]).sum())
        print(f"validate-store: {len(hit)} loci in store, mismatched bits = {bad} (of {len(hit) * n_t})")
        assert bad == 0


if __name__ == "__main__":
    main()
