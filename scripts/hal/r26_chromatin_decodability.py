#!/usr/bin/env python3
"""R26 step 1: chromatin decodability. ENCODE peak-overlap tracks (binary, 4,165-track store = the 2,492 histone+DNase tracks of raw2492 plus 1,673 TF
ChIP-seq tracks) are decoded from each non-ENCODE embedding with a ridge probe (frozen chromosome folds, per-fold PCA on training chromosomes).
AUROC per track (pooled out-of-fold; per-chromosome AUROC feeds the chromosome-bootstrap CI), averaged per assay family.
Outputs outputs/paper_state_info_v1/r26/{per_track_<arm>.csv,results.csv} + summary.md.   python scripts/hal/r26_chromatin_decodability.py [--smoke]
"""
import argparse
import time

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

import state_info_common as S

FAMILY = {"Histone ChIP-seq": "histone", "DNase-seq": "dnase", "TF ChIP-seq": "tf"}


def auroc_cols(Y, P):
    """AUROC per column (Y binary, P scores); NaN if a class has < 5 rows."""
    n1 = Y.sum(0); n0 = len(Y) - n1
    r = rankdata(P, axis=0)
    a = ((r * Y).sum(0) - n1 * (n1 + 1) / 2) / np.maximum(n1 * n0, 1)
    return np.where((n1 >= 5) & (n0 >= 5), a, np.nan)


def tracks(U, min_pos):
    from cpg_repr_benchmark.encode_atlas.compression import TrackStore
    cfg = yaml.safe_load(open(S.ROOT / "configs/regulatory_embeddings.yaml"))
    ts = TrackStore(S.ROOT / cfg["store"])
    Y = ts.matrix[ts.rows_for(U.cpg_idx.to_numpy())].toarray().astype(np.uint8)  # (n, 4165) binary peak overlap
    inv = pd.read_csv(S.ROOT / "outputs/encode_atlas_v1/feature_inventory.csv").set_index("feature_column")
    keep = np.flatnonzero((Y.sum(0) >= min_pos) & (inv.reindex(np.arange(Y.shape[1])).encode_assay.isin(FAMILY).to_numpy()))
    meta = inv.reindex(keep)[["encode_assay", "encode_target", "encode_biosample"]].assign(feature_column=keep)
    meta["track_family"] = meta.encode_assay.map(FAMILY)
    return Y[:, keep], meta.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*"); ap.add_argument("--pca-dim", type=int, default=512)
    ap.add_argument("--n-fit", type=int, default=60000); ap.add_argument("--min-pos", type=int, default=200); ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.min_pos, a.chunk = 32, 3000, 100, 400
        a.arms = a.arms or ["cpgpt_large_locus", "deepcpg_dna_locus"]
    S.selfcheck()
    od = S.outdir("r26", a.smoke); cache = od.parent / "r25"; cache.mkdir(parents=True, exist_ok=True)
    U = S.universe(a.smoke); ids, fold, chrom = U.cpg_idx.to_numpy(), U.fold.to_numpy(), U.chrom.to_numpy()
    Y, meta = tracks(U, a.min_pos); T = Y.shape[1]
    print(f"{len(U)} CpGs, {T} tracks:", meta.track_family.value_counts().to_dict(), flush=True)
    bb = S.boot(); rows = []
    for arm in a.arms or list(S.ARMS):
        t0 = time.time(); store = S.load_store(arm); X = store.load(ids)
        P = np.zeros(Y.shape, np.float32)
        for f in range(5):
            Z = S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, cache))
            for s in range(0, T, a.chunk):
                te, o, _ = S.ridge_fold(Z, Y[:, s:s + a.chunk], fold, f)
                P[te, s:s + a.chunk] = o
            print(arm, "fold", f + 1, "/ 5", flush=True)
        pooled = auroc_cols(Y, P)
        by_chr = np.stack([auroc_cols(Y[chrom == c], P[chrom == c]) for c in bb.names])  # (22, T)
        m = meta.assign(arm=arm, auroc_pooled=pooled, auroc_chrom_mean=np.nanmean(by_chr, axis=0), n_pos=Y.sum(0))
        m.to_csv(od / f"per_track_{arm}.csv", index=False)
        for fam in ("histone", "dnase", "tf", "all"):
            sel = np.ones(T, bool) if fam == "all" else (meta.track_family == fam).to_numpy()
            if not sel.any():
                continue
            A = np.nanmean(by_chr[:, sel], axis=1)  # per-chromosome mean AUROC over the family's tracks
            rep = A[bb.draws].mean(1)  # chromosome bootstrap (shared draws)
            rows.append(dict(arm=arm, family=S.FAMILY[arm], context_bp=S.ARMS[arm], track_family=fam, n_tracks=int(sel.sum()),
                             mean_auroc_pooled=np.nanmean(pooled[sel]), mean_auroc_chrom=A.mean(), ci_lo=np.percentile(rep, 2.5), ci_hi=np.percentile(rep, 97.5)))
        print(arm, "done in", round(time.time() - t0), "s", flush=True)
        del X, P
    R = pd.DataFrame(rows); R.to_csv(od / "results.csv", index=False)
    (od / "summary.md").write_text("# R26 step 1: chromatin decodability (mean AUROC over tracks of a family)\n\n```\n"
        + R.pivot_table(index=["family", "arm"], columns="track_family", values="mean_auroc_chrom").round(3).to_string() + "\n```\n\nCIs (chromosome bootstrap) in results.csv.\n")
    print((od / "summary.md").read_text())


if __name__ == "__main__":
    main()
