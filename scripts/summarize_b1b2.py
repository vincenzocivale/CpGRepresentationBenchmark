#!/usr/bin/env python3
"""Aggregate B1/B2 baselines + frozen panel (validation view, mask 0.50) into outputs/b1_b2_baselines/summary.csv and the figure."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/b1_b2_baselines"
RUNS = OUT / "runs/masking/tcga_array_genomewide"
FROZEN_DIM = {"regulatory_raw2492": 2492, "cpgpt_large_locus": 512, "deepcpg_dna_locus": 128, "alphagenome_locus": 1536,
              "enformer_latent_native": 3072, "ntv3_post_latent_native": 1536, "ntv3_pre_latent_native": 1536, "sei_latent_native": 15360}


def _m(path):
    s = json.loads(Path(path).read_text())
    return s["evaluation"]["seen"]["mask_0.50"]


def collect() -> pd.DataFrame:
    rows = []
    man = yaml.safe_load((ROOT / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml").read_text())["runs"]
    for k, r in man.items():  # frozen arms: validation summaries only (the test folder is never opened)
        p = ROOT / r["run_dir"] / "evaluation/validation/summary.json"
        if p.exists():
            m = _m(p)
            rows.append({"group": "frozen", "arm": r["arm"], "seed": r["seed"], "dim": FROZEN_DIM[r["arm"]], **_pick(m)})
    cfgs = {Path(c).stem.rsplit("__seed", 1)[0]: yaml.safe_load(Path(c).read_text()) for c in glob.glob(str(ROOT / "configs/experiments/b1_b2/*__seed17.yaml"))}
    for arm, c in cfgs.items():
        for s in (17, 42, 97):
            f = glob.glob(str(RUNS / arm / f"native_frozen/seed_{s}/*/evaluation/validation/summary.json"))
            if f:
                m = _m(f[0])
                rep = c["representation"]
                rows.append({"group": rep["provenance"]["role"], "arm": arm, "seed": s, "dim": rep["provenance"]["dim"], **_pick(m)})
    df = pd.DataFrame(rows)
    if len(df):
        for s, sub in df.groupby("seed"):  # prior-only: identical panel => prior_mse is the prior-only predictor
            rows.append({"group": "B1", "arm": "b1_prior_only", "seed": s, "dim": 0, "mse": sub.prior_mse.iloc[0], "mae": np.nan, "skill": 0.0, "prior_mse": sub.prior_mse.iloc[0]})
    knn = OUT / "knn/summary.json"
    if knn.exists():
        k = json.loads(knn.read_text())
        for kk, m in k["results"]["mask_0.50"].items():
            rows.append({"group": "B1", "arm": f"b1_knn_{kk}", "seed": 0, "dim": 0, **_pick(m)})
    return pd.DataFrame(rows)


def _pick(m):
    return {"mse": m["mse"], "mae": m["mae"], "skill": m["skill_vs_prior"], "prior_mse": m["prior_mse"]}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["group", "arm", "dim"], sort=False)
    s = g.agg(n_seeds=("seed", "nunique"), mse_mean=("mse", "mean"), mse_sd=("mse", "std"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
              skill_mean=("skill", "mean"), skill_sd=("skill", "std"), prior_mse=("prior_mse", "mean")).reset_index()
    return s.sort_values(["group", "dim", "arm"])


def figure(s: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    srcs = ["regulatory_raw2492", "enformer_latent_native", "sei_latent_native", "alphagenome_locus", "ntv3_post_latent_native", "ntv3_pre_latent_native", "cpgpt_large_locus"]
    get = lambda arm: s[s.arm == arm]
    prior = get("b1_prior_only").mse_mean
    if len(prior):
        a1.axvline(prior.iloc[0], color="0.4", ls=":", lw=1)
        a1.text(prior.iloc[0], -0.7, " prior only", color="0.3", fontsize=7)
    g = get("b2_gauss_d128")
    if len(g):
        a1.axvspan(g.mse_mean.iloc[0] - g.mse_sd.fillna(0).iloc[0], g.mse_mean.iloc[0] + g.mse_sd.fillna(0).iloc[0], color="0.85")
        a1.axvline(g.mse_mean.iloc[0], color="0.4", lw=1)
        a1.text(g.mse_mean.iloc[0], -0.7, " Gaussian d=128", color="0.3", fontsize=7)
    for y, src in enumerate(srcs):
        for arm, mk, c, lab in ((src, "*", "#1b6ca8", "native frozen"), (f"b2_{src}_rp128", "s", "#d95f02", "random proj d=128"), (f"b2_{src}_pca128", "o", "#1b9e77", "PCA d=128 (train loci)")):
            r = get(arm)
            if len(r):
                a1.errorbar(r.mse_mean.iloc[0], y, xerr=r.mse_sd.fillna(0).iloc[0], marker=mk, ms=11 if mk == "*" else 7, color=c, capsize=2, label=lab if y == 0 else None)
    a1.set_yticks(range(len(srcs)), srcs)
    a1.invert_yaxis()
    a1.set_xlabel("validation MSE, mask 0.50 (mean +- SD, 3 seeds)")
    a1.set_title("Common dimension d=128: native vs projected")
    h, l = a1.get_legend_handles_labels()
    a1.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=7, frameon=False)
    d = s[(s.group == "frozen") | s.arm.isin(["b1_prior_only", "b1_constant", "b1_lookup", "b1_annotations", "b1_kmer4"]) | s.arm.str.startswith("b1_knn_k10")].sort_values("mse_mean")
    col = ["#1b6ca8" if g == "frozen" else "#999999" for g in d.group]
    a2.barh(d.arm, d.mse_mean, xerr=d.mse_sd.fillna(0), color=col, height=0.6)
    a2.set_xlim(max(0, d.mse_mean.min() * 0.9), d.mse_mean.max() * 1.03)
    a2.invert_yaxis()
    a2.set_xlabel("validation MSE, mask 0.50")
    a2.set_title("B1 baselines (grey) vs frozen arms (blue)")
    for y, v in enumerate(d.mse_mean):
        a2.text(v, y, f" {v:.4f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))


if __name__ == "__main__":
    df = collect()
    df.to_csv(OUT / "per_run.csv", index=False)
    s = summarize(df)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.to_string())
    figure(s, OUT / "b1_b2_figure.png")
