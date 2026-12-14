#!/usr/bin/env python3
"""Genomic anatomy of the imputation advantage on the saved one-shot TEST predictions (no model is re-run).

Companion of error_anatomy.py: same inputs (the 24 frozen runs, mask 0.50, seed-averaged predictions), new strata
that test *where in the genome* the sequence-to-function advantage lies, using only locus annotations that are
external to the imputation task:

  pmd        fraction of 157 WGBS samples (Decato et al. 2020, lifted to GRCh38) in which the CpG lies in a partially
             methylated domain: bins <2%, 2-10%, 10-30%, 30-60%, >60%  (1 = never/rarely PMD, 5 = constitutive PMD)
  rt         quintile of consensus replication timing (UW Repli-seq, 15 lines; z-scored); 1 = latest replicating
  tss        log10 distance to the nearest TSS: <1 kb, 1-5 kb, 5-50 kb, >50 kb
  density    tertile of CpG density (CpGs in +-100 bp window, GRCh38); 1 = lowest
  gc         tertile of GC content; 1 = lowest
  probe      Infinium probe design: 1 = type I, 2 = type II
  ctx_x_var  CpG-island context (island, shore, shelf, open sea) x tertile of across-sample training variance
  pmd_x_var  PMD bin (5) x tertile of across-sample training variance

Outputs (outputs/paper_error_anatomy_v2_genomic/):
  strata_genomic.csv     per representation and stratum level: n, MSE, MSE_ref, skill, within-CpG r, slope (+95% CIs)
  contrasts_genomic.csv  per stratum level and pair (A vs B): relative MSE difference (A-B)/B, skill difference,
                         paired bootstrap 95% CI over test samples, and the share of the total error reduction of
                         A over B that falls in this stratum ('share_of_gain'), with the share of masked entries
  levels.csv             human-readable label and CpG count per stratum level

Bootstrap: 1,000 resamples of test samples, the same draws for every representation (paired). CPU only.
Usage: python error_anatomy_genomic.py [--root REPO] [--boot 1000]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

ARMS = ["enformer_latent_native", "sei_latent_native", "alphagenome_locus", "ntv3_post_latent_native",
        "regulatory_raw2492", "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native"]
SEEDS = [17, 42, 97]
PAIRS = [(a, "cpgpt_large_locus") for a in ARMS[:5]] + [(a, "ntv3_pre_latent_native") for a in ARMS[:5]] \
    + [(a, "deepcpg_dna_locus") for a in ARMS[:5]] + [("ntv3_post_latent_native", "ntv3_pre_latent_native")]
PMD_EDGES = np.array([0.02, 0.10, 0.30, 0.60])
PMD_LABELS = ["<2%", "2-10%", "10-30%", "30-60%", ">60%"]
TSS_EDGES = np.log10(np.array([1e3, 5e3, 5e4]))
TSS_LABELS = ["<1 kb", "1-5 kb", "5-50 kb", ">50 kb"]
CTX_LABELS = ["island", "shore", "shelf", "open sea"]
NSTAT = 8
# R58: NTv3 2026 arms, every arm at seed 17 (the v2 readers have one seed)
ARMS_V2 = ["ntv3_v2_post", "ntv3_v2_pre", "ntv3_post_latent_native", "ntv3_pre_latent_native", "cpgpt_large_locus", "deepcpg_dna_locus",
           "enformer_latent_native", "sei_latent_native", "alphagenome_locus"]
PAIRS_V2 = [(a, r) for a in ("ntv3_v2_post", "ntv3_v2_pre") for r in ("cpgpt_large_locus", "deepcpg_dna_locus")] + [
    ("ntv3_v2_post", "ntv3_v2_pre"), ("ntv3_v2_post", "ntv3_post_latent_native"), ("ntv3_v2_pre", "ntv3_pre_latent_native")] + [
    (a, "ntv3_v2_pre") for a in ("enformer_latent_native", "sei_latent_native", "alphagenome_locus")]  # S2F arms (seed 17) vs NTv3-pre-2026


def run_dirs(root: Path) -> dict[tuple[str, int], Path]:
    man = yaml.safe_load((root / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml").read_text())
    out = {}

    def walk(o):
        if isinstance(o, dict):
            if "run_dir" in o:
                rd = Path(o["run_dir"]); parts = rd.parts
                arm = next(a for a in ARMS if a in parts)
                seed = int(next(p for p in parts if p.startswith("seed_"))[5:])
                out[(arm, seed)] = root / rd
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(man)
    assert len(out) == 24 and all((a, s) in out for a in ARMS for s in SEEDS), sorted(out)
    return out


def load(rd: Path, mask: str):
    z = np.load(rd / f"evaluation/test/seen/mask_{mask}/predictions.npz")
    return {k: z[k] for k in ("prediction", "target", "prior_prediction", "target_matrix_column", "sample_index")}


def tertile(x):
    return np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x)


def quintile(x):
    return np.searchsorted(np.quantile(x, [.2, .4, .6, .8]), x)


def suff(dp, do, err2, ref2, groups, ng):
    f = lambda w: np.bincount(groups, w, ng)
    return np.stack([f(None), f(do), f(dp), f(do * do), f(dp * dp), f(dp * do), f(err2), f(ref2)], -1)


def summarise(S):
    n, so, sp, soo, spp, spo, se, sr = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vo = soo / n - (so / n) ** 2; vp = spp / n - (sp / n) ** 2; c = spo / n - so * sp / n ** 2
        return {"n": n, "mse": se / n, "mse_ref": sr / n, "skill": 1 - se / sr, "slope": c / vo, "r": c / np.sqrt(vo * vp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--mask", default="0.50")
    ap.add_argument("--out", help="output folder relative to --root (default: the 2025 folder, or the R58 one with --v2)")
    ap.add_argument("--v2", action="store_true", help="R58: NTv3 2026 arms vs CpGPT/DeepCpG/NTv3 2025 at seed 17; writes outputs/paper_error_anatomy_r58_ntv3v2026")
    a = ap.parse_args()
    global ARMS, SEEDS, PAIRS
    root = Path(a.root); out = root / ("outputs/paper_error_anatomy_r58_ntv3v2026" if a.v2 else "outputs/paper_error_anatomy_v2_genomic"); out = root / a.out if a.out else out; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261022)
    rds = run_dirs(root)
    if a.v2:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent / "hal")); import r58_ms  # R58_MS=1: NTv3 2026 at seeds 17/42/97 like every other arm
        rds |= r58_ms.v2_runs(root)
        ARMS, SEEDS, PAIRS = ARMS_V2, list(r58_ms.SEEDS), PAIRS_V2

    # ---- locus annotations, aligned to the columns of the methylation matrix
    with h5py.File(root / "data/methylation/tcga_array_official_full.h5") as h:
        cpg = h["cpg_idx"][:]
    cov = pd.read_parquet(root / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx").loc[cpg]
    pmd = pd.read_parquet(root / "data/derived/bioval_v2/pmd_decato2020/cpg_pmd_summary_universe.parquet").set_index("cpg_idx").loc[cpg]
    rt = pd.read_parquet(root / "data/derived/bioval_v2/replication_domains/cpg_rt_universe.parquet").set_index("cpg_idx").loc[cpg]
    var = np.load(root / "outputs/genomic_stratified/train_locus_var.npz")["var"]
    assert len(var) == len(cpg) == len(cov) == len(pmd) == len(rt)
    ctx = cov["context"].map({"island": 0, "shore": 1, "shelf": 2, "open_sea": 3}).to_numpy().astype(int)
    vter = tertile(var)
    pmd_bin = np.searchsorted(PMD_EDGES, pmd["pmd_frac_all_samples"].to_numpy(), side="right")
    rtz = rt["rt_consensus_z"].to_numpy().astype(float)
    rt_bin = np.full(len(rtz), -1); okrt = np.isfinite(rtz); rt_bin[okrt] = quintile(rtz[okrt])
    locus_strata = {
        "pmd": (pmd_bin, PMD_LABELS),
        "rt": (rt_bin, ["Q1 (latest)", "Q2", "Q3", "Q4", "Q5 (earliest)"]),
        "tss": (np.searchsorted(TSS_EDGES, cov["tss_dist"].to_numpy(), side="right"), TSS_LABELS),
        "density": (tertile(cov["cpg_density_hg38"].to_numpy()), ["low", "mid", "high"]),
        "gc": (tertile(cov["gc_content"].to_numpy()), ["low", "mid", "high"]),
        "probe": (cov["probe_type"].map({"I": 0, "II": 1}).to_numpy().astype(int), ["type I", "type II"]),
        "ctx_x_var": (ctx * 3 + vter, [f"{c} / var {v}" for c in CTX_LABELS for v in ("low", "mid", "high")]),
        "pmd_x_var": (pmd_bin * 3 + vter, [f"PMD {p} / var {v}" for p in PMD_LABELS for v in ("low", "mid", "high")]),
    }
    levels = [{"stratum": s, "level": k + 1, "label": lab, "n_cpg_universe": int((g == k).sum())}
              for s, (g, labs) in locus_strata.items() for k, lab in enumerate(labs)]
    pd.DataFrame(levels).to_csv(out / "levels.csv", index=False)

    # ---- predictions (seed mean), shared cells
    Z, ref = {}, None
    for arm in ARMS:
        zs = [load(rds[(arm, s)], a.mask) for s in SEEDS]
        for z in zs[1:]:
            assert np.array_equal(z["sample_index"], zs[0]["sample_index"])
            assert np.array_equal(z["target_matrix_column"], zs[0]["target_matrix_column"])
            assert np.allclose(z["target"], zs[0]["target"], equal_nan=True)
        if ref is None:
            ref = zs[0]
        else:
            assert np.array_equal(zs[0]["target_matrix_column"], ref["target_matrix_column"]), arm
            assert np.allclose(zs[0]["target"], ref["target"], equal_nan=True), arm
        Z[arm] = np.mean([z["prediction"] for z in zs], 0)
    t, pr, col = ref["target"], ref["prior_prediction"], ref["target_matrix_column"]
    ok = np.isfinite(t) & np.isfinite(pr) & np.all([np.isfinite(p) for p in Z.values()], 0)
    nsamp = t.shape[0]; si = np.broadcast_to(np.arange(nsamp)[:, None], t.shape)[ok]
    t1, pr1, col1 = t[ok], pr[ok], col[ok]; do = t1 - pr1; ref2 = do ** 2
    print(f"{ok.sum()} masked entries in {nsamp} test samples", flush=True)

    # ---- per-(sample, stratum) sufficient statistics for every representation, one bootstrap table shared by all
    draws = rng.integers(0, nsamp, (a.boot, nsamp))
    rows_s, rows_c = [], []
    for sname, (g_locus, labs) in locus_strata.items():
        g = g_locus[col1]; keep = g >= 0; ns = len(labs)
        S = {}
        for arm, p in Z.items():
            p1 = p[ok]; dp = p1 - pr1; err2 = (p1 - t1) ** 2
            S[arm] = suff(dp[keep], do[keep], err2[keep], ref2[keep], (si[keep] * ns + g[keep]), nsamp * ns).reshape(nsamp, ns, NSTAT)
        est = {arm: summarise(S[arm].sum(0)) for arm in ARMS}
        bs = {arm: [summarise(S[arm][idx].sum(0)) for idx in draws] for arm in ARMS}
        for arm in ARMS:
            for k in range(ns):
                r = {"stratum": sname, "level": k + 1, "label": labs[k], "arm": arm}
                r |= {m: float(v[k]) for m, v in est[arm].items()}
                for m in est[arm]:
                    vals = np.array([b[m][k] for b in bs[arm]])
                    r[f"{m}_lo"], r[f"{m}_hi"] = (float(np.nanpercentile(vals, q)) for q in (2.5, 97.5))
                rows_s.append(r)
        n_tot = S[ARMS[0]][:, :, 0].sum()
        for A, B in PAIRS:
            se_a, se_b = S[A][:, :, 6], S[B][:, :, 6]     # per-(sample, stratum) summed squared errors
            gain_tot = (se_b - se_a).sum()
            for k in range(ns):
                rel = lambda ea, eb: float((ea - eb) / eb)
                ma, mb = est[A]["mse"][k], est[B]["mse"][k]
                rel_bs = np.array([(b[k] - c[k]) / c[k] for b, c in zip([x["mse"] for x in bs[A]], [x["mse"] for x in bs[B]])])
                dsk_bs = np.array([b[k] - c[k] for b, c in zip([x["skill"] for x in bs[A]], [x["skill"] for x in bs[B]])])
                rows_c.append({"stratum": sname, "level": k + 1, "label": labs[k], "A": A, "B": B,
                               "n_entries": int(est[A]["n"][k]), "share_of_entries": float(est[A]["n"][k] / n_tot),
                               "mse_A": float(ma), "mse_B": float(mb), "rel_delta_mse": rel(ma, mb),
                               "rel_delta_mse_lo": float(np.percentile(rel_bs, 2.5)), "rel_delta_mse_hi": float(np.percentile(rel_bs, 97.5)),
                               "delta_skill": float(est[A]["skill"][k] - est[B]["skill"][k]),
                               "delta_skill_lo": float(np.percentile(dsk_bs, 2.5)), "delta_skill_hi": float(np.percentile(dsk_bs, 97.5)),
                               "share_of_gain": float((se_b[:, k] - se_a[:, k]).sum() / gain_tot)})
        print(f"stratum {sname}: done", flush=True)

    pd.DataFrame(rows_s).to_csv(out / "strata_genomic.csv", index=False)
    pd.DataFrame(rows_c).to_csv(out / "contrasts_genomic.csv", index=False)
    (out / "README.txt").write_text(__doc__)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
