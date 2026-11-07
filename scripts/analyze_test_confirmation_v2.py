"""Prespecified analysis of docs/CONFIRMATORY_FREEZE_V2.md sections 5-6.

Reads (read-only) <run_dir>/evaluation/<view>/seen/mask_*/{metrics.json,predictions.npz} for the 24 runs listed in
configs/experiments/test_confirmation_v2/freeze_manifest.yaml.  --view test (default) | validation (code validation only).
Never writes into the repo's run directories.

    python analyze_test_confirmation_v2.py --view test --out-dir outputs/test_confirmation_v2/analysis
    python analyze_test_confirmation_v2.py --view validation --out-dir <scratch>
Place it in scripts/ of the repo (ROOT = parent of its directory) or pass --root.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse, json, sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

DEFAULT_ROOT = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
SEEDS = [17, 42, 97]
MASKS = ["0.15", "0.30", "0.50", "0.70", "0.90"]
REF = "regulatory_raw2492"
CPGPT, DEEP = "cpgpt_large_locus", "deepcpg_dna_locus"
S2F = ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native"]
NTV3_POST, NTV3_PRE = "ntv3_post_latent_native", "ntv3_pre_latent_native"
ARMS = [REF, CPGPT, DEEP, NTV3_PRE] + S2F
SHORT = {REF: "raw2492", CPGPT: "CpGPT-large", DEEP: "DeepCpG-DNA", NTV3_PRE: "NTv3-pre", "alphagenome_locus": "AlphaGenome",
         "enformer_latent_native": "Enformer", NTV3_POST: "NTv3-post", "sei_latent_native": "Sei"}


def contrasts():
    """(arm, reference, family); delta = arm - reference, expected < 0 for the confirmatory ones."""
    c = [(a, r, "P1") for a in S2F for r in (CPGPT, DEEP)]
    c.append((NTV3_POST, NTV3_PRE, "P2"))
    c += [(REF, r, "P3") for r in (CPGPT, DEEP)]
    conf = set((a, r) for a, r, _ in c)
    for a in ARMS:
        if a != REF:
            c.append((a, REF, "D_vs_raw2492"))
    for a, r in itertools.combinations([NTV3_PRE, CPGPT, DEEP], 2):
        c.append((a, r, "D_among_seq_derived"))
    assert len(conf) == 11
    return c


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m); out[o] = adj
    return out


def cells(ref, alt):
    """Paired per-(patient,block) cell sums; same pairing validation as statistics.paired_bootstrap."""
    key = ["patient", "column", "block"]
    pr = ref.merge(alt, on=key, suffixes=("_r", "_a"), how="outer", validate="one_to_one", indicator=True)
    if (not pr["_merge"].eq("both").all() or not np.allclose(pr.target_r, pr.target_a, atol=1e-7)
            or not np.array_equal(pr.n_r, pr.n_a)):
        raise ValueError("Predictions are not paired on identical patients, loci and observations")
    delta = (pr.squared_error_a - pr.squared_error_r).to_numpy()
    base = pr.squared_error_r.to_numpy(); obs = pr.n_r.to_numpy()
    patients, pi = np.unique(pr.patient, return_inverse=True)
    blocks, bi = np.unique(pr.block, return_inverse=True)
    shape = (len(patients), len(blocks)); flat = pi * len(blocks) + bi
    f = lambda w: np.bincount(flat, weights=w, minlength=int(np.prod(shape))).reshape(shape)
    return {"d": f(obs * delta), "b": f(obs * base), "n": f(obs), "labels": (tuple(patients), tuple(blocks)),
            "n_pairs": len(pr), "n_obs": int(obs.sum())}


_W = {}
def weights(P, B, reps, seed):
    """Identical RNG stream to statistics.paired_bootstrap (interleaved patient/block multinomials)."""
    k = (P, B, reps, seed)
    if k not in _W:
        rng = np.random.default_rng(seed); pw, bw = [], []
        for _ in range(reps):
            pw.append(rng.multinomial(P, np.full(P, 1 / P))); bw.append(rng.multinomial(B, np.full(B, 1 / B)))
        _W[k] = (np.asarray(pw), np.asarray(bw))
    return _W[k]


def boot_cells(c, reps, seed):
    P, B = c["n"].shape
    pw, bw = weights(P, B, reps, seed)
    wd = np.sum((pw @ c["d"]) * bw, 1); wb = np.sum((pw @ c["b"]) * bw, 1); n = np.sum((pw @ c["n"]) * bw, 1)
    ok = n > 0
    est = np.full(reps, np.nan); est[ok] = wd[ok] / n[ok]
    point = c["d"].sum() / c["n"].sum(); base = c["b"].sum() / c["n"].sum()
    return point, base, est


def ci_p(point, est):
    e = est[np.isfinite(est)]
    return (np.quantile(e, [.025, .975]), (1 + np.sum(np.abs(e - point) >= abs(point))) / (1 + len(e)))


def forest(df, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2dd"
    seedcol = {17: "#2a78d6", 42: "#eb6834", 97: "#1baf7a"}  # categorical slots 1-3 (validated all-pairs)
    conf = df[df.family.isin(["P1", "P2", "P3"])]
    desc = df[~df.family.isin(["P1", "P2", "P3"])]
    groups = [("Confirmatory (P1-P3), expected delta < 0", conf), ("Descriptive", desc)]
    nrows = sum(len(set(zip(g.arm, g.reference))) for _, g in groups)
    fig, axes = plt.subplots(2, 1, figsize=(9, 0.42 * nrows + 3.2), facecolor=surface,
                             gridspec_kw={"height_ratios": [len(set(zip(conf.arm, conf.reference))), len(set(zip(desc.arm, desc.reference)))]})
    for ax, (title, g) in zip(axes, groups):
        ax.set_facecolor(surface)
        pairs = list(dict.fromkeys(zip(g.arm, g.reference)))
        for i, (a, r) in enumerate(pairs):
            y = len(pairs) - 1 - i
            s = g[(g.arm == a) & (g.reference == r)]
            for _, row in s[s.seed != "mean"].iterrows():
                sd = int(row.seed); yy = y + {17: .22, 42: 0, 97: -.22}[sd]
                ax.plot([row.ci_lo, row.ci_hi], [yy, yy], color=seedcol[sd], lw=1.2, solid_capstyle="round")
                ax.plot(row.delta_mse, yy, "o", ms=4.5, color=seedcol[sd], mec=surface, mew=1)
            m = s[s.seed == "mean"].iloc[0]
            ax.plot([m.ci_lo, m.ci_hi], [y + .38] * 2, color=ink, lw=2)
            ax.plot(m.delta_mse, y + .38, "D", ms=5.5, color=ink, mec=surface, mew=1)
        ax.axvline(0, color=ink2, lw=.8)
        ax.set_yticks(range(len(pairs))); ax.set_yticklabels([f"{SHORT[a]} vs {SHORT[r]}" for a, r in pairs][::-1],
                                                             fontsize=8, color=ink)
        ax.set_ylim(-.6, len(pairs) - .1)
        ax.set_title(title, loc="left", fontsize=9, color=ink)
        ax.grid(axis="x", color=grid, lw=.6); ax.set_axisbelow(True)
        ax.tick_params(colors=ink2, labelsize=8)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[1].set_xlabel("paired delta MSE at mask 0.50 (arm - reference); 95% patient x 1 Mb block bootstrap CI", color=ink2, fontsize=8)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="-", color=seedcol[s], label=f"seed {s}") for s in SEEDS]
    h.append(Line2D([], [], marker="D", ls="-", color=ink, lw=2, label="seed mean"))
    fig.legend(handles=h, loc="upper right", ncol=4, fontsize=8, frameon=False, labelcolor=ink2)
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(path, dpi=200, facecolor=surface); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=["test", "validation"], default="test")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--manifest", default="configs/experiments/test_confirmation_v2/freeze_manifest.yaml")
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    root = Path(a.root); sys.path.insert(0, str(root / "src"))
    from cpg_repr_benchmark.encode_atlas.statistics import paired_bootstrap, prediction_table
    from cpg_repr_benchmark.data.methylation import read_axis
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    man = yaml.safe_load((root / a.manifest).read_text())
    runs = {}
    for arm in ARMS:
        for s in SEEDS:
            r = man["runs"][f"{arm}__seed{s}"]
            if r["status"] != "complete":
                sys.exit(f"{arm} seed {s} not complete in manifest")
            runs[(arm, s)] = root / r["run_dir"]
    # ---- metrics (all masks) + sanity of view
    rows = []
    for (arm, s), d in runs.items():
        for m in MASKS:
            p = d / "evaluation" / a.view / "seen" / f"mask_{m}" / "metrics.json"
            if not p.exists():
                sys.exit(f"missing {p}")
            j = json.loads(p.read_text())
            if j.get("patient_view") != a.view:
                sys.exit(f"{p}: patient_view={j.get('patient_view')} != {a.view}")
            rows.append({"arm": arm, "seed": s, "mask": float(m), "mse": j["mse"], "mae": j["mae"], "mas_pcc": j["mas_pcc"],
                         "mac_pcc": j["mac_pcc"], "prior_mse": j["prior_mse"], "skill_vs_prior": j["skill_vs_prior"],
                         "n_pairs": j["n_pairs"]})
    met = pd.DataFrame(rows)
    met.to_csv(out / f"metrics_all_masks_{a.view}.csv", index=False)
    prim = met[met["mask"] == 0.5]
    summ = prim.groupby("arm").agg(**{f"{k}_mean": (k, "mean") for k in ["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]},
                                   mse_min=("mse", "min"), mse_max=("mse", "max")).loc[ARMS]
    summ.to_csv(out / f"summary_mask050_{a.view}.csv")
    sweep = met.groupby(["arm", "mask"])[["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]].mean().reset_index()
    sweep.to_csv(out / f"mask_sweep_seedmean_{a.view}.csv", index=False)
    # ---- prediction tables at mask 0.50
    cfg0 = yaml.safe_load((runs[(REF, 17)] / "resolved_config.yaml").read_text())
    _, names = read_axis(root / cfg0["dataset"]["methylation_h5"])
    registry = pd.read_parquet(root / "outputs/encode_atlas_v1/loci.parquet")
    tabs = {}
    for k, d in runs.items():
        with np.load(d / "evaluation" / a.view / "seen/mask_0.50/predictions.npz") as h:
            tabs[k] = prediction_table({x: h[x] for x in h.files}, registry, names)
    # ---- contrasts
    res = []
    cons = contrasts()
    for arm, ref, fam in cons:
        cs = {s: cells(tabs[(ref, s)], tabs[(arm, s)]) for s in SEEDS}
        ests, pts, bases = {}, {}, {}
        for s in SEEDS:
            pts[s], bases[s], ests[s] = boot_cells(cs[s], a.replicates, a.seed)
            lab = cs[s]["labels"]
            if s != SEEDS[0]:
                assert lab == cs[SEEDS[0]]["labels"], "patient/block axes differ between seeds"
        if (arm, ref) == (S2F[0], CPGPT):  # self-check against the repo implementation
            for s in SEEDS:
                r = paired_bootstrap(tabs[(ref, s)], tabs[(arm, s)], seed=a.seed, replicates=a.replicates)
                ci, _ = ci_p(pts[s], ests[s])
                assert abs(r["delta_mse"] - pts[s]) < 1e-12 and np.allclose(r["ci95"], ci, atol=1e-12), "bootstrap mismatch"
        for s in SEEDS:
            ci, p = ci_p(pts[s], ests[s])
            res.append({"family": fam, "arm": arm, "reference": ref, "seed": str(s), "delta_mse": pts[s],
                        "rel_delta_mse": pts[s] / bases[s], "ci_lo": ci[0], "ci_hi": ci[1], "p_boot": p,
                        "n_pairs": cs[s]["n_pairs"], "n_obs": cs[s]["n_obs"]})
        # seed mean: same resampling draw applied to every seed, then averaged
        mp = np.mean([pts[s] for s in SEEDS]); me = np.mean([ests[s] for s in SEEDS], 0)
        mb = np.mean([bases[s] for s in SEEDS])
        ci, p = ci_p(mp, me)
        res.append({"family": fam, "arm": arm, "reference": ref, "seed": "mean", "delta_mse": mp, "rel_delta_mse": mp / mb,
                    "ci_lo": ci[0], "ci_hi": ci[1], "p_boot": p, "n_pairs": cs[17]["n_pairs"], "n_obs": cs[17]["n_obs"]})
        print(f"  {fam:22s} {SHORT[arm]:12s} vs {SHORT[ref]:12s} mean d={mp:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]", flush=True)
    df = pd.DataFrame(res)
    # 'tend to' flag (all 3 seeds, CI excludes 0, same sign)
    flags = {}
    for (arm, ref), g in df[df.seed != "mean"].groupby(["arm", "reference"]):
        neg, pos = (g.ci_hi < 0).all(), (g.ci_lo > 0).all()
        flags[(arm, ref)] = "better_3of3" if neg else "worse_3of3" if pos else "no"
    df["tend_to_flag"] = [flags[(r.arm, r.reference)] for r in df.itertuples()]
    df["expected_direction_met"] = df.tend_to_flag.eq("better_3of3") & df.family.isin(["P1", "P2", "P3"])
    # Holm sensitivity over the 11 confirmatory comparisons (per seed and on seed mean)
    df["holm_p"] = np.nan
    cm = df.family.isin(["P1", "P2", "P3"])
    for s in SEEDS + ["mean"]:
        m = cm & (df.seed == str(s))
        df.loc[m, "holm_p"] = holm(df.loc[m, "p_boot"].to_numpy())
    df.to_csv(out / f"paired_delta_mse_{a.view}.csv", index=False)
    conf = df[cm & (df.seed == "mean")][["family", "arm", "reference", "delta_mse", "ci_lo", "ci_hi", "tend_to_flag", "holm_p"]]
    js = {"view": a.view, "replicates": a.replicates, "bootstrap_seed": a.seed, "n_confirmatory": int(len(conf)),
          "n_confirmatory_tending_better_3of3": int((conf.tend_to_flag == "better_3of3").sum()),
          "summary_mask050": summ.round(6).reset_index().to_dict("records"),
          "confirmatory_seed_mean": conf.round(6).to_dict("records"),
          "note": "Holm is sensitivity only; CIs not multiplicity-corrected; bootstrap over patients x 1 Mb blocks, not over init seeds."}
    (out / f"analysis_{a.view}.json").write_text(json.dumps(js, indent=1))
    if not a.no_figure:
        forest(df, out / f"forest_delta_mse_{a.view}.png")
    print(summ.round(5).to_string()); print(conf.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
