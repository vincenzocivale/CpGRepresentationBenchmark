#!/usr/bin/env python3
"""R17 layer probe: mean beta / SD / replication timing from NTv3-pre intermediate layers (scripts/build_ntv3_layer_embeddings.py).

Same probe as the R25 'embedding' variant (per-fold PCA-512 fitted on training chromosomes, ridge, frozen 5 chromosome folds, pooled OOF R2,
chromosome block-bootstrap CI), but on the CpGs of the layer store only. Reference rows on the SAME CpGs: the existing last-layer stores
ntv3_pre_latent_native and ntv3_post_latent_native (+ the full-universe R25 value of each in `r25_full_universe`). dc7 must match pre_last.
Outputs outputs/paper_state_info_v1/r17/{results.csv,summary.md}.   CPU only.
  python scripts/hal/r17_layer_probe.py --layers-h5 data/cache/representations/ntv3_pre_layers/ntv3_pre_layers.h5 [--smoke]
  R48: all layers, --targets mean_beta,sd_beta --out-name r17_all
"""
import argparse

import h5py
import numpy as np
import pandas as pd

import state_info_common as S

TARGETS = ("mean_beta", "sd_beta", "rt")
REF = {"pre_last": "ntv3_pre_latent_native", "post_last": "ntv3_post_latent_native"}


class Mem:
    """In-memory stand-in for EmbeddingStore (load(cpg_ids), dim), as S.pca_fold needs."""
    def __init__(self, ids, X):
        self.o = np.argsort(ids); self.ids = ids[self.o]; self.X = X; self.dim = X.shape[1]

    def load(self, q):
        return self.X[self.o[np.searchsorted(self.ids, q)]].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers-h5", required=True); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--targets", default=",".join(TARGETS)); ap.add_argument("--out-name", default="r17", help="R48: r17_all keeps the R17 outputs")
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=60000)
    ap.add_argument("--ref-pre", default=REF["pre_last"]); ap.add_argument("--ref-post", default=REF["post_last"])
    ap.add_argument("--r25-dir", default="outputs/paper_state_info_v1/r25", help="where arm_<ref>.csv of the full-universe R25 reference rows live")
    ap.add_argument("--name-prefix", default="pre", help="variant prefix of the layer rows (R58: pre2026 would keep the 2025 names apart)")
    a = ap.parse_args()
    ref = {"pre_last": a.ref_pre, "post_last": a.ref_post}
    if a.smoke:
        a.pca_dim, a.n_fit = 32, 3000
    S.selfcheck()
    od = S.outdir(a.out_name, a.smoke); keep = a.targets.split(",")
    with h5py.File(a.layers_h5) as h:
        ids = h["cpg_idx"][:]; names = sorted((k[6:] for k in h if k.startswith("layer_")), key=lambda l: (l[:2] == "dc", int(l[2:])))  # depth order
        V = {f"{a.name_prefix}_{l}": Mem(ids, h[f"layer_{l}"][:]) for l in names}
    U = S.universe(); U = U[U.cpg_idx.isin(ids)].reset_index(drop=True)
    assert len(U) == len(ids), "layer-store CpGs missing from the universe"
    for k, arm in ref.items():
        V[k] = S.load_store(arm)
    cid, fold, valid, chrom = U.cpg_idx.to_numpy(), U.fold.to_numpy(), U.valid.to_numpy(), U.chrom.to_numpy()[U.valid.to_numpy()]
    Y = U[["mean", "sd", "rt"]].to_numpy(np.float64)
    print(f"{len(U)} CpGs, {int(valid.sum())} valid, folds {np.bincount(fold).tolist()}", flush=True)
    bb, rows = S.boot(), []
    for vi, (name, st) in enumerate(V.items()):
        X = st.load(cid); oof = np.full((valid.sum(), 3), np.nan)
        for f in range(5):
            Z = S.project(X, S.pca_fold(name, st, U, f, a.pca_dim, a.n_fit, od))
            te, o, _ = S.ridge_fold(Z[valid], Y[valid], fold[valid], f)
            oof[te] = o
        assert np.isfinite(oof).all()
        for t, tn in enumerate(TARGETS):
            if tn not in keep:
                continue
            v, lo, hi, _ = S.r2_ci(bb, Y[valid][:, t], oof[:, t], chrom)
            rows.append(dict(variant=name, target=tn, r2=v, ci_lo=lo, ci_hi=hi, n=len(chrom)))
        print(name, f"step {vi + 1}/{len(V)}", flush=True)
    R = pd.DataFrame(rows)
    full = pd.read_csv(S.ROOT / a.r25_dir / f"arm_{a.ref_pre}.csv")
    full = pd.concat([full, pd.read_csv(S.ROOT / a.r25_dir / f"arm_{a.ref_post}.csv")])
    full = full[(full.metric == "r2") & (full.variant == "embedding")].assign(variant=lambda d: d.arm.map({v: k for k, v in ref.items()}))
    R = R.merge(full[["variant", "target", "value"]].rename(columns={"value": "r25_full_universe"}), how="left", on=["variant", "target"])
    R.to_csv(od / "results.csv", index=False)
    piv = R.pivot_table(index="variant", columns="target", values="r2", sort=False)[keep]
    (od / "summary.md").write_text("# R17 layer probe (R2, chromosome-held-out, same CpGs for all rows)\n\n```\n" + piv.round(3).to_string()
                                   + "\n```\n\nFull-universe R25 reference (all 408k CpGs): see `r25_full_universe` in results.csv (pre_last, post_last only).\n")
    print((od / "summary.md").read_text())


if __name__ == "__main__":
    main()
