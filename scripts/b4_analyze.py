#!/usr/bin/env python3
"""B4 analysis (validation patients only; mask 0.50 primary). Never reads evaluation/test.

  python scripts/b4_analyze.py --level 0
  python scripts/b4_analyze.py --level 1 --bseeds 101 102 103
Contrast = X - Y (negative: X better). Per backbone/adapter: decoder-seed-averaged paired cells, crossed patient x 1 Mb block
bootstrap (2000 reps, seed 17; same RNG stream as encode_atlas.statistics). Subsets: heldout (chr8/chr9 CpGs) and seen (all other chromosomes).
Across backbones (Level 1): mean and 95% t-interval (df = n-1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_test_confirmation_v2 import boot_cells, cells, ci_p  # noqa: E402

from cpg_repr_benchmark.data.methylation import read_axis  # noqa: E402
from cpg_repr_benchmark.encode_atlas.statistics import prediction_table  # noqa: E402

DEC = (17, 42, 97)
B4 = ROOT / "outputs/b4_training_objective/benchmark/masking/tcga_array_genomewide"
POST = ROOT / "outputs/ntv3_posthoc/benchmark/masking/tcga_array_genomewide"
OUT = ROOT / "outputs/b4_training_objective/analysis"
PRE, PST = "ntv3_pre_latent_native", "ntv3_post_latent_native"
_cache: dict = {}


def run_dir(rep: str, s: int) -> Path:
    for base in (B4, POST):
        for d in sorted((base / rep / "native_frozen" / f"seed_{s}").glob("*")):
            if (d / "evaluation/validation/summary.json").exists():
                return d
    raise FileNotFoundError(f"{rep} seed {s}")


def have(rep: str) -> bool:
    try:
        [run_dir(rep, s) for s in DEC]
        return True
    except FileNotFoundError:
        return False


def table(rep: str, s: int, ctx: dict) -> pd.DataFrame:
    k = (rep, s)
    if k not in _cache:
        with np.load(run_dir(rep, s) / "evaluation/validation/seen/mask_0.50/predictions.npz") as h:
            _cache[k] = prediction_table({x: h[x] for x in h.files}, ctx["registry"], ctx["names"])
    return _cache[k]


def subset(t: pd.DataFrame, which: str) -> pd.DataFrame:
    held = t.block.str.startswith(("chr8:", "chr9:"))
    return t[held] if which == "heldout" else t[~held] if which == "seen" else t


def contrast(x: str, y: str, which: str, ctx: dict, reps=2000) -> dict:
    cs = [cells(subset(table(y, s, ctx), which), subset(table(x, s, ctx), which)) for s in DEC]
    assert all(c["labels"] == cs[0]["labels"] for c in cs)
    avg = {"d": np.mean([c["d"] for c in cs], 0), "b": np.mean([c["b"] for c in cs], 0), "n": cs[0]["n"]}
    point, base, est = boot_cells(avg, reps, 17)
    (lo, hi), p = ci_p(point, est)
    return {"x": x, "y": y, "subset": which, "delta_mse": point, "ci_lo": lo, "ci_hi": hi, "p_boot": p, "mse_y": base,
            "relative": point / base, "n_obs": int(cs[0]["n_obs"])}


def mse(rep: str, which: str, ctx: dict) -> float:
    v = []
    for s in DEC:
        t = subset(table(rep, s, ctx), which)
        v.append(np.average(t.squared_error, weights=t.n))
    return float(np.mean(v))


def context():
    cfg = json.loads(json.dumps(__import__("yaml").safe_load((ROOT / "configs/experiments/masking/ntv3_pre_latent__seed42.yaml").read_text())))
    _, names = read_axis(ROOT / cfg["dataset"]["methylation_h5"])
    return {"registry": pd.read_parquet(ROOT / "outputs/encode_atlas_v1/loci.parquet"), "names": names}


def level0(ctx):
    arms = {a: f"b4_l0_{a}" for a in ("func", "perm", "shift", "seq", "rand")}
    avail = {a: r for a, r in arms.items() if have(r)}
    pairs = [("func", "perm"), ("func", "shift"), ("func", "seq"), ("func", "rand")]
    rows = []
    for which in ("heldout", "seen", "all"):
        for a, b in pairs:
            if a in avail and b in avail:
                rows.append({"level": 0, **contrast(avail[a], avail[b], which, ctx)})
        if "func" in avail:
            rows.append({"level": 0, **contrast(avail["func"], PRE, which, ctx)})
            rows.append({"level": 0, **contrast(PST, avail["func"], which, ctx)})
    m = [{"rep": r, "subset": w, "mse_mask050": mse(r, w, ctx)} for r in [PRE, PST, *avail.values()] for w in ("heldout", "seen", "all")]
    pd.DataFrame(rows).to_csv(OUT / "level0_contrasts.csv", index=False)
    pd.DataFrame(m).to_csv(OUT / "level0_mse.csv", index=False)
    print(pd.DataFrame(rows).round(5).to_string())


def level1(ctx, bseeds, extra):
    def rep(arm, b):
        return f"b4_{arm}_bs{b}"
    pairs = [("B", "A"), ("B", "C"), ("B", "D"), ("C", "A"), ("D", "A"), *[(e, "A") for e in extra]]
    rows = []
    for which in ("heldout", "seen", "all"):
        for x, y in pairs:
            for b in bseeds:
                if have(rep(x, b)) and have(rep(y, b)):
                    rows.append({"level": 1, "bseed": b, **contrast(rep(x, b), rep(y, b), which, ctx)})
        for b in bseeds:
            if have(rep("A", b)):
                rows.append({"level": 1, "bseed": b, **contrast(rep("A", b), PRE, which, ctx)})
                rows.append({"level": 1, "bseed": b, **contrast(PST, rep("A", b), which, ctx)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "level1_contrasts_per_backbone.csv", index=False)
    agg = []
    for (x, y, w), g in df.groupby(["x", "y", "subset"]):
        d = g.delta_mse.to_numpy()
        n = len(d)
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        agg.append({"x": x, "y": y, "subset": w, "n_backbones": n, "mean_delta": d.mean(), "t_lo": d.mean() - h, "t_hi": d.mean() + h,
                    "all_neg": bool((d < 0).all()), "all_pos": bool((d > 0).all()),
                    "all_boot_ci_excl0": bool(((g.ci_hi < 0) | (g.ci_lo > 0)).all())})
    pd.DataFrame(agg).to_csv(OUT / "level1_contrasts_aggregate.csv", index=False)
    print(pd.DataFrame(agg).round(5).to_string())
    arms = sorted({rep(a, b) for a in ["A", "B", "C", "D", *extra] for b in bseeds if have(rep(a, b))})
    pd.DataFrame([{"rep": r, "subset": w, "mse_mask050": mse(r, w, ctx)} for r in [PRE, PST, *arms] for w in ("heldout", "seen", "all")]
                 ).to_csv(OUT / "level1_mse.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--bseeds", type=int, nargs="*", default=[101, 102, 103])
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c = context()
    level0(c) if a.level == 0 else level1(c, a.bseeds, a.extra)
