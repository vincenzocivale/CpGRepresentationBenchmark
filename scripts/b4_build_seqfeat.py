#!/usr/bin/env python3
"""B4: per-chromosome sequence-derived feature maps (see b4/seqfeat.py) at 128 bp. Needs hg38 FASTA, RepeatMasker bed, GENCODE v47 table."""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.b4.genome import AUTOSOMES, BIN, n_bins
from cpg_repr_benchmark.b4.seqfeat import FEATURES, smooth_maps

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
RMSK = "/data2/gmattei/Tools/SVhawkeye-master/database/hg38/hg38_rmsk.bed.gz"
GENCODE = "/data2/amagi/GenomicsLLM/DatabasesHg38/GencodeTable_47_hg38_Parsed4GASOLINEAnno_UTR_Canonical_Full.txt"


def _binsum(x: np.ndarray, nb: int) -> np.ndarray:
    pad = nb * BIN - len(x)
    if pad:
        x = np.concatenate([x, np.zeros(pad, x.dtype)])
    return x.reshape(nb, BIN).sum(1, dtype=np.float64)


def _cov(starts, ends, L):
    d = np.zeros(L + 1, np.int16)
    np.add.at(d, starts, 1)
    np.add.at(d, np.minimum(ends, L), -1)
    return np.cumsum(d[:L]) > 0


def one(args):
    c, out, rm, tss = args
    fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
    s = np.frombuffer(str(fa[c][:]).encode(), np.uint8)
    L, nb = len(s), n_bins(len(s))
    valid = np.isin(s, np.frombuffer(b"ACGT", np.uint8))
    nv = np.maximum(_binsum(valid.astype(np.uint8), nb), 1)
    gc = _binsum(((s == 67) | (s == 71)).astype(np.uint8), nb) / nv
    cg = _binsum(np.concatenate([((s[:-1] == 67) & (s[1:] == 71)), [False]]).astype(np.uint8), nb) / nv
    base = [gc, cg]
    r = rm[rm.c == c]
    for cls in (None, "LINE", "SINE", "LTR"):
        rr = r if cls is None else r[r.cls == cls]
        base.append(_binsum(_cov(rr.s.to_numpy(np.int64), rr.e.to_numpy(np.int64), L).astype(np.uint8), nb) / BIN)
    t = np.sort(tss[c])
    ctr = np.arange(nb) * BIN + BIN // 2
    i = np.clip(np.searchsorted(t, ctr), 1, len(t) - 1)
    dist = np.minimum(np.abs(ctr - t[i - 1]), np.abs(t[i] - ctr))
    base.append(np.log10(1.0 + dist))
    np.save(out / f"seqfeat_{c}.npy", smooth_maps(np.stack(base).astype(np.float32)))
    return c, nb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/b4_training_objective/data")
    p.add_argument("--chroms", nargs="*", default=list(AUTOSOMES))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out)
    rm = pd.read_csv(RMSK, sep="\t", header=None, names=["c", "s", "e", "name", "x", "y"], usecols=[0, 1, 2, 3])
    rm["cls"] = rm.name.str.split("-").str[1].str.split("/").str[0]
    g = pd.read_csv(GENCODE, sep="\t", usecols=["Chr", "Start", "End", "Strand", "Genic Element"])
    g = g[g["Genic Element"] == "Full Transcript"]
    g["tss"] = np.where(g.Strand == "+", g.Start, g.End)
    tss = {c: g.loc[g.Chr == c, "tss"].to_numpy(np.int64) for c in AUTOSOMES}
    with Pool(a.workers) as pool:
        print(pool.map(one, [(c, out, rm, tss) for c in a.chroms], chunksize=1))
    print("features", FEATURES)


if __name__ == "__main__":
    main()
