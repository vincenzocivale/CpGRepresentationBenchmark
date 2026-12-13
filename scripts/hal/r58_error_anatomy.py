#!/usr/bin/env python3
"""R58 copy for the NTv3 2026 test runs (seed 17). Writes outputs/paper_error_anatomy_r58_v1/ (the v1 folder is not touched).

Descriptive anatomy of imputation errors on the saved one-shot TEST predictions (no model is re-run).

Reads, read-only, <run_dir>/evaluation/test/seen/mask_*/predictions.npz of the 24 runs in the test freeze manifest
and outputs/genomic_stratified/train_locus_var.npz (per-CpG beta variance over training samples).
Writes CSVs to outputs/paper_error_anatomy_r58_v1/ (and nothing else).
Strata: all; var_decile (1 = least variable); beta_bin (observed beta, 10 bins); context (1 island, 2 shore, 3 shelf, 4 open sea).

All statistics are computed on deviations from the per-CpG training mean (the reference forecast):
  d_obs = beta - beta_bar,  d_pred = beta_hat - beta_bar
  slope  = cov(d_pred, d_obs) / var(d_obs)   (1 = calibrated, 0 = total collapse onto the per-CpG mean)
  r      = corr(d_pred, d_obs)               (within-CpG, between-sample correlation, pooled over cells)
  vratio = var(d_pred) / var(d_obs)
  skill  = 1 - MSE / MSE_ref
Each CpG appears in ~2 test samples per mask draw, so statistics are pooled over cells within strata, not per CpG.
Primary: mask 0.50, seed-averaged predictions; CIs from a bootstrap over test samples (B = 1000).

Usage: python error_anatomy.py [--root REPO] [--masks 0.50] [--boot 1000]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ARMS = ["ntv3_v2_post", "ntv3_v2_pre"]  # R58: the two NTv3 2026 readers (one seed); copy of outputs/paper_error_anatomy_v1/error_anatomy.py, only arms, seeds, manifest and output folder differ
SEEDS = [17]
BETA_EDGES = np.linspace(0, 1, 11)                    # 10 bins of observed beta
ABS_EDGES = np.array([0, .05, .1, .2, .3, .5, 1.01])  # |error| thresholds for the tail table
NCAL = 20                                             # bins of d_pred for the reliability curve


def run_dirs(root: Path) -> dict[tuple[str, int], Path]:
    man = json.loads((root / "configs/experiments/test_ntv3_v2_v1/freeze_manifest.json").read_text())
    out = {(e["arm"], e["seed"]): root / e["run_dir"] for e in man["runs"].values()}
    assert sorted(out) == [(a, 17) for a in sorted(ARMS)], sorted(out)
    return out


def load(rd: Path, mask: str):
    z = np.load(rd / f"evaluation/test/seen/mask_{mask}/predictions.npz")
    return {k: z[k] for k in ("prediction", "target", "prior_prediction", "target_matrix_column", "sample_index")}


def suff(dp, do, err2, ref2, groups, ng):
    """Per-(sample, stratum) sufficient statistics. groups: flat int index sample*ns + stratum."""
    f = lambda w: np.bincount(groups, w, ng)
    return np.stack([f(None), f(do), f(dp), f(do * do), f(dp * dp), f(dp * do), f(err2), f(ref2), f(dp - do)], -1)


def summarise(S):
    """S[..., 9] summed over samples -> statistics."""
    n, so, sp, soo, spp, spo, se, sr, sb = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vo = soo / n - (so / n) ** 2; vp = spp / n - (sp / n) ** 2; c = spo / n - so * sp / n ** 2
        return {"n": n, "mse": se / n, "mse_ref": sr / n, "skill": 1 - se / sr, "bias": sb / n,
                "slope": c / vo, "r": c / np.sqrt(vo * vp), "vratio": vp / vo}


def boot(S, B, rng):
    """S: (n_samples, n_strata, 9). Returns dict of (lo, hi) arrays over strata."""
    ns = S.shape[0]; draws = []
    for _ in range(B):
        idx = rng.integers(0, ns, ns)
        draws.append(summarise(S[idx].sum(0)))
    return {k: (np.nanpercentile([d[k] for d in draws], 2.5, 0), np.nanpercentile([d[k] for d in draws], 97.5, 0))
            for k in draws[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
    ap.add_argument("--masks", nargs="+", default=["0.50"])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    root = Path(a.root); out = root / "outputs/paper_error_anatomy_r58_v1"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261019)
    rds = run_dirs(root)
    var = np.load(root / "outputs/genomic_stratified/train_locus_var.npz")["var"]
    vdec = np.searchsorted(np.quantile(var, np.linspace(0, 1, 11)[1:-1]), var)   # 0 = least variable
    # CpG-island context per matrix column (1 island, 2 shore, 3 shelf, 4 open sea)
    import h5py
    with h5py.File(root / "data/methylation/tcga_array_official_full.h5") as h:
        cpg = h["cpg_idx"][:]
    u = pd.read_parquet(root / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx").loc[cpg]
    ctx = u["context"].map({"island": 0, "shore": 1, "shelf": 2, "open_sea": 3}).to_numpy()
    assert not np.isnan(ctx).any()
    ctx = ctx.astype(int)

    rows_strata, rows_cal, rows_tail, rows_sample = [], [], [], []
    for mask in a.masks:
        ref = None
        for arm in ARMS:
            Z = [load(rds[(arm, s)], mask) for s in SEEDS]
            for z in Z[1:]:   # the three seeds must share samples, cells and targets
                assert np.array_equal(z["sample_index"], Z[0]["sample_index"])
                assert np.array_equal(z["target_matrix_column"], Z[0]["target_matrix_column"])
                assert np.allclose(z["target"], Z[0]["target"], equal_nan=True)
            if ref is None:
                ref = Z[0]
            else:             # ... and so must all representations
                assert np.array_equal(Z[0]["target_matrix_column"], ref["target_matrix_column"]), arm
            preds = {"seedmean": np.mean([z["prediction"] for z in Z], 0)} | {str(s): z["prediction"] for s, z in zip(SEEDS, Z)}
            t, pr, col = Z[0]["target"], Z[0]["prior_prediction"], Z[0]["target_matrix_column"]
            ok = np.isfinite(t) & np.isfinite(pr) & np.all([np.isfinite(p) for p in preds.values()], 0)
            nsamp = t.shape[0]; si = np.broadcast_to(np.arange(nsamp)[:, None], t.shape)[ok]
            t1, pr1, col1 = t[ok], pr[ok], col[ok]
            do = t1 - pr1; ref2 = do ** 2
            strata = {"all": np.zeros(len(t1), int), "var_decile": vdec[col1],
                      "beta_bin": np.clip(np.digitize(t1, BETA_EDGES[1:-1]), 0, 9), "context": ctx[col1]}
            for tag, p in preds.items():
                p1 = p[ok]; dp = p1 - pr1; err = p1 - t1; err2 = err ** 2
                for sname, g in strata.items():
                    ns = int(g.max()) + 1 if sname != "all" else 1
                    S = suff(dp, do, err2, ref2, si * ns + g, nsamp * ns).reshape(nsamp, ns, 9)
                    est = summarise(S.sum(0))
                    ci = boot(S, a.boot, rng) if tag == "seedmean" else None
                    for k in range(ns):
                        r = {"mask": mask, "arm": arm, "pred": tag, "stratum": sname, "level": k + 1 if sname != "all" else 0}
                        r |= {m: float(v[k]) for m, v in est.items()}
                        if ci:
                            r |= {f"{m}_lo": float(ci[m][0][k]) for m in ci} | {f"{m}_hi": float(ci[m][1][k]) for m in ci}
                        rows_strata.append(r)
                if tag != "seedmean":
                    continue
                # reliability curve: bins of predicted deviation -> mean observed deviation
                q = np.quantile(dp, np.linspace(0, 1, NCAL + 1)); b = np.clip(np.searchsorted(q[1:-1], dp), 0, NCAL - 1)
                cnt = np.bincount(b, None, NCAL)
                rows_cal += [{"mask": mask, "arm": arm, "bin": k + 1, "n": int(cnt[k]),
                              "mean_dpred": float(np.bincount(b, dp, NCAL)[k] / cnt[k]),
                              "mean_dobs": float(np.bincount(b, do, NCAL)[k] / cnt[k])} for k in range(NCAL)]
                # error tails, model vs reference forecast
                for name, e in (("model", np.abs(err)), ("reference", np.abs(do))):
                    h = np.histogram(e, ABS_EDGES)[0] / len(e)
                    rows_tail.append({"mask": mask, "arm": arm, "source": name,
                                      **{f"q{int(x * 100)}": float(np.quantile(e, x)) for x in (.5, .9, .95, .99)},
                                      **{f"frac_gt_{lo}": float(h[i:].sum()) for i, lo in enumerate(ABS_EDGES[:-1]) if lo > 0}})
                # per-sample errors (sample_index = row of the TCGA matrix, for later joins with metadata)
                se = np.bincount(si, err2, nsamp); sr = np.bincount(si, ref2, nsamp); n = np.bincount(si, None, nsamp)
                rows_sample += [{"mask": mask, "arm": arm, "sample_index": int(Z[0]["sample_index"][i]), "n": int(n[i]),
                                 "mse": float(se[i] / n[i]), "mse_ref": float(sr[i] / n[i]), "skill": float(1 - se[i] / sr[i])}
                                for i in range(nsamp)]
            print(f"mask {mask} {arm}: done", flush=True)

    pd.DataFrame(rows_strata).to_csv(out / "strata.csv", index=False)
    pd.DataFrame(rows_cal).to_csv(out / "reliability.csv", index=False)
    pd.DataFrame(rows_tail).to_csv(out / "error_tails.csv", index=False)
    pd.DataFrame(rows_sample).to_csv(out / "per_sample.csv", index=False)
    (out / "README.txt").write_text(__doc__)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
