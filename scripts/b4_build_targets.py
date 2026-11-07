#!/usr/bin/env python3
"""B4: build the bit-packed 128-bp peak raster for all 4,165 ENCODE experiments (feature_inventory order).

  python scripts/b4_build_targets.py --out outputs/b4_training_objective/data [--chroms chr21] [--workers 12]
Also writes track_table.csv (column order = raster bit order, assay group, raw2492 column or -1) and prevalence_<chrom>.npy.
"""
from __future__ import annotations

import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cpg_repr_benchmark.b4.genome import AUTOSOMES, intervals_to_bins, n_bins, pack_into

SRC = Path("data/external/functional/locus_features_v1/regulatory/sources")
FAI = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta.fai"


def track_table() -> pd.DataFrame:
    d = pd.read_csv("outputs/encode_atlas_v1/feature_inventory.csv", low_memory=False).sort_values("feature_column").reset_index(drop=True)
    grp = d.encode_assay.map({"Histone ChIP-seq": "histone", "DNase-seq": "dnase", "TF ChIP-seq": "tf"})
    out = pd.DataFrame({"bit": np.arange(len(d)), "feature_column": d.feature_column, "accession": d.encode_accession,
                        "file": d.file_accession, "assay": d.encode_assay, "group": grp, "target": d.encode_target,
                        "biosample": d.encode_biosample})
    raw = np.full(len(d), -1)
    m = out.group.isin(["histone", "dnase"]).to_numpy()
    raw[m] = np.arange(m.sum())
    out["raw2492_col"] = raw
    return out


def _parse(args):
    t, f, tmp = args
    b = pd.read_csv(SRC / f"{f}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"])
    b = b[b.c.isin(AUTOSOMES)]
    d = {c: (g.s.to_numpy(np.int64), g.e.to_numpy(np.int64)) for c, g in b.groupby("c")}
    pickle.dump(d, open(tmp / f"{t}.pkl", "wb"))
    return t


def _chrom(args):
    c, length, tmp, out, T = args
    nb = n_bins(length)
    buf = np.zeros((nb, -(-T // 8)), np.uint8)
    cnt = np.zeros(T, np.int64)
    for t in range(T):
        d = pickle.load(open(tmp / f"{t}.pkl", "rb"))
        if c in d:
            cov = intervals_to_bins(*d[c], nb)
            pack_into(buf, t, cov)
            cnt[t] = cov.sum()
    np.save(out / f"raster_{c}.npy", buf)
    np.save(out / f"prevalence_count_{c}.npy", cnt)
    return c, nb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/b4_training_objective/data")
    p.add_argument("--chroms", nargs="*", default=list(AUTOSOMES))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_intervals"; tmp.mkdir(exist_ok=True)
    tt = track_table(); tt.to_csv(out / "track_table.csv", index=False)
    lens = dict(l.split("\t")[:2] for l in open(FAI))
    with Pool(a.workers) as pool:
        if len(list(tmp.glob("*.pkl"))) < len(tt):
            list(pool.imap_unordered(_parse, [(t, f, tmp) for t, f in zip(tt.bit, tt.file)], chunksize=16))
        res = pool.map(_chrom, [(c, int(lens[c]), tmp, out, len(tt)) for c in a.chroms], chunksize=1)
    pd.DataFrame(res, columns=["chrom", "n_bins"]).to_csv(out / "chrom_bins.csv", index=False, mode="a" if False else "w")
    print(res)


if __name__ == "__main__":
    main()
