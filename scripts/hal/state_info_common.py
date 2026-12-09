"""Shared pieces of the state-information analyses R25 / R26 / R27.

Rules: all folds are by chromosome (frozen 5-fold map, seed 17); every fitted transform (PCA, residualisation) is fitted on
training chromosomes of that fold only; per-CpG targets come from TRAIN patients only (mean_beta_decodability target file).
Reuses: EmbeddingStore / load_arm_specs, chrom_probes (private Gram helpers), BlockBootstrap, baselines.{kmer_frequencies,pca_fit}.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark import mean_beta_decodability as M  # noqa: E402
from cpg_repr_benchmark.biological_validation_v2.metrics import auroc_binary  # noqa: E402
from cpg_repr_benchmark.bioval_v2_launch import chrom_probes as cp  # noqa: E402
from cpg_repr_benchmark.bioval_v2_launch.block_bootstrap import (  # noqa: E402
    BlockBootstrap, RankPlan, block_index, percentile_ci, weighted_auroc, weighted_mean, weighted_r2)
from cpg_repr_benchmark.bioval_v2_launch.embedding_eval import EmbeddingStore, load_arm_specs  # noqa: E402
from cpg_repr_benchmark.representations import baselines as B  # noqa: E402

OUT = ROOT / os.environ.get("STATE_INFO_OUT", "outputs/paper_state_info_v1")  # R34 Caduceus runs write to outputs/paper_state_info_v1/r34 (existing results untouched)
FASTA = ROOT / "data/external/reference/hg38.fa"
RMSK = ROOT / "data/external/ucsc_hg38/rmsk.txt.gz"  # UCSC hg38 rmsk (public; downloaded 2026-11-07)
# arm -> (input context length in bp, note). NTv3: sidecar `context_length` of the stores; AlphaGenome: build script --window 2**20.
ARMS = {
    "sei_latent_native": 4096, "enformer_latent_native": 196608, "alphagenome_locus": 1048576,
    "ntv3_post_latent_native": 65536, "ntv3_pre_latent_native": 65536, "cpgpt_large_locus": 2000, "deepcpg_dna_locus": 1000,
}
# R34 Caduceus-Ph (built by scripts/build_caduceus_embedding.py, which writes configs/posthoc/caduceus_arms.yaml): joins the arm list once its store exists
if (ROOT / "configs/posthoc/caduceus_arms.yaml").exists():
    ARMS["caduceus_ph_locus"] = 131072
# R55 NTv3 v2 (revised checkpoints, 1 Mb): joined once scripts/register_ntv3_v2_arms.py has written the yaml; v1 entries untouched
if (ROOT / "configs/posthoc/ntv3_v2_arms.yaml").exists():
    ARMS.update({"ntv3_v2_pre": 1048576, "ntv3_v2_post": 1048576})
ENCODE = ("regulatory_raw2492", "regulatory_histone_dnase_v1")  # reference arms (ENCODE peak tracks, no sequence model)
FAMILY = {"sei_latent_native": "S2F", "enformer_latent_native": "S2F", "alphagenome_locus": "S2F", "ntv3_post_latent_native": "S2F",
          "ntv3_pre_latent_native": "gLM", "caduceus_ph_locus": "gLM", "ntv3_v2_pre": "gLM", "ntv3_v2_post": "S2F", "cpgpt_large_locus": "methylation FM", "deepcpg_dna_locus": "methylation FM",
          "regulatory_raw2492": "ENCODE", "regulatory_histone_dnase_v1": "ENCODE"}
THREADS = int(os.environ.get("OMP_NUM_THREADS", "4"))

# Composition feature set, read here only: COMP_FEATURES=k4 (default: k-mers k<=4 + GC/CpG o/e, 346 features) or c1370 (the 1,370 features of the R31 trees:
# k-mers k<=5 in the 2-kb window + GC/CpG o/e at 200 bp / 1 kb / 5 kb). With c1370 every output folder except INDEP gets the suffix _c1370 (never overwrites k4 results)
# and the composition enters every probe as a 1,370-wide input does for a representation: per-fold PCA-512 (pca_fold), then the same ridge (comp_design).
FEAT = os.environ.get("COMP_FEATURES", "k4")
assert FEAT in ("k4", "c1370"), f"COMP_FEATURES must be k4 or c1370, got {FEAT}"
SUF = "_c1370" if FEAT == "c1370" else ""
INDEP = {"r31", "r18"}  # do not depend on the linear composition probe (trees + their cache; type priors)
# files of a k4 folder that stay valid under c1370 and are symlinked into the _c1370 folder (never in smoke, so smoke runs recompute everything)
LINK = {"r25": ("pca_*.npz",), "r19": ("loadings.npz",), "r40": ("targets_*.npz", "arm_*.csv", "bins_*.csv", "bins_v2_*.csv", "oof_*.npz"),
        "r41": ("arm_*.csv", "bins_*.csv", "bins_v2_*.csv", "oof_*.npz"), "r44": ("arm_*.csv", "baseline_oof.npz")}


def name(n):
    """Folder name of an analysis under the active feature set."""
    return n if n in INDEP else n + SUF


def sib(od, n):
    """Sibling analysis folder of output dir od (same parent), under the active feature set."""
    return od.parent / name(n)


def link_unchanged(dst, src, patterns):
    """Symlink the composition-independent files of src into dst (skip names with 'composition' and existing files)."""
    for pat in patterns:
        for p in src.glob(pat):
            if "composition" not in p.name and not (dst / p.name).exists():
                (dst / p.name).symlink_to(p.resolve())


def outdir(name_, smoke):
    d = OUT / ("smoke" if smoke else "") / name(name_)
    d.mkdir(parents=True, exist_ok=True)
    if SUF and not smoke and name_ in LINK:
        link_unchanged(d, OUT / name_, LINK[name_])
    return d


def universe(smoke=False, n_smoke=20000):
    """All 408,399 array CpGs sorted by cpg_idx with train-patient mean beta, SD (sqrt of train-patient variance), RT and fold."""
    L = pd.read_parquet(ROOT / "outputs/encode_atlas_v1/loci.parquet", columns=["cpg_idx", "chr", "pos"]).sort_values("cpg_idx")
    L = L.rename(columns={"chr": "chrom"}).reset_index(drop=True)
    ids = L.cpg_idx.to_numpy(np.int64)
    t = np.load(ROOT / "outputs/mean_beta_decodability_v1/target_train_mean_beta.npz")
    o = np.argsort(t["cpg_idx"]); pos = np.searchsorted(t["cpg_idx"][o], ids)
    assert (t["cpg_idx"][o][pos] == ids).all(), "target does not cover the universe"
    L["mean"] = t["mean"][o[pos]]; L["sd"] = np.sqrt(t["variance"][o[pos]])
    rt = pd.read_parquet(ROOT / "data/derived/bioval_v2/replication_domains/cpg_rt_universe.parquet", columns=["cpg_idx", "rt_consensus_z"])
    L["rt"] = rt.set_index("cpg_idx").rt_consensus_z.reindex(ids).to_numpy(np.float64)
    L["fold"] = M.folds_for(L.chrom.to_numpy())
    L["valid"] = np.isfinite(L[["mean", "sd", "rt"]]).all(axis=1)
    if smoke:  # shortcut: random CpGs (all chromosomes) + the CpGs of two small EWAS tasks so the EWAS path runs; never for results
        keep = set(np.random.default_rng(0).choice(len(L), n_smoke, replace=False))
        keep |= set(np.flatnonzero(assign_elements(L, rmsk_young()) >= 0))
        for task in ("graves_disease", "psoriasis"):
            d = pd.read_csv(ROOT / f"data/registry/ewas_v3/{task}_primary_main_pairs.csv.gz")
            keep |= set(np.searchsorted(ids, np.r_[d.positive_cpg_idx, d.background_cpg_idx]))
        L = L.iloc[np.sort(list(keep))].reset_index(drop=True)
    return L


def rmsk_young():
    """Young repeat copies from RepeatMasker: AluY*, AluSx/AluSz low divergence (milliDiv <= its 25th percentile), L1HS + L1PA2-5."""
    r = pd.read_csv(RMSK, sep="\t", header=None, usecols=[2, 5, 6, 7, 10], names=["div", "chrom", "start", "end", "rep"])
    fam = pd.Series(index=r.index, dtype=object)
    s = r.rep.str.match(r"^Alu(Sx|Sz)")
    fam[r.rep.str.startswith("AluY")] = "AluY"
    fam[s & (r["div"] <= r.loc[s, "div"].quantile(0.25))] = "AluS_lowdiv"  # shortcut: milliDiv (substitution divergence), not Kimura-CpG-adjusted
    fam[r.rep.isin(["L1HS", "L1PA2", "L1PA3", "L1PA4", "L1PA5"])] = "L1_young"
    return r[fam.notna()].assign(family=fam.dropna()).reset_index(drop=True)


def assign_elements(U, E):
    """Row of E (young element) containing each CpG of U, -1 if none (first containing element by start)."""
    out = np.full(len(U), -1)
    for c, g in U.groupby("chrom"):
        e = E[E.chrom == c].sort_values("start")
        if e.empty:
            continue
        p0 = g.pos.to_numpy() - 1; i = np.searchsorted(e.start.to_numpy(), p0, side="right") - 1
        ok = (i >= 0) & (p0 < e.end.to_numpy()[np.maximum(i, 0)])
        out[g.index.to_numpy()[ok]] = e.index.to_numpy()[i[ok]]
    return out


def gc_oe(w):
    """(GC fraction, CpG observed/expected) of a sequence string."""
    c, g, cg, v = w.count("C"), w.count("G"), w.count("CG"), sum(w.count(b) for b in "ACGT")
    return (c + g) / max(v, 1), (cg * v / (c * g) if c and g else 0.0)


def load_store(arm):
    return EmbeddingStore(load_arm_specs(ROOT, (arm,))[arm], ROOT, verify_sha=False)  # shortcut: registered sha not recomputed (25 GB Sei)


# ------------------------------------------------------------------ composition (2 kb k-mers, GC and CpG o/e at 200 bp / 1 kb / 5 kb)
def composition(U, kmax, cache_dir):
    if FEAT == "c1370" and kmax < 5 and cache_dir.name != "r31":  # the matrix R31 built: k<=5 + 6 window features = 1,370 columns; same layout, columns 4:20 and -6: are the matching features
        kmax, cache_dir = 5, cache_dir.parent / "r31"; cache_dir.mkdir(exist_ok=True)
    path = cache_dir / f"composition_k{kmax}_n{len(U)}.npy"
    if path.exists():
        return np.load(path)
    from pyfaidx import Fasta
    fa = Fasta(str(FASTA), as_raw=True, sequence_always_upper=True)
    out = np.zeros((len(U), sum(4 ** k for k in range(1, kmax + 1)) + 6), np.float32)
    nk = out.shape[1] - 6
    for s in range(0, len(U), 20000):
        sl = U.iloc[s:s + 20000]; w2k, wide = [], []
        for c, p in zip(sl.chrom, sl.pos):
            p0 = int(p) - 1; a = max(p0 - 2500, 0); seq = str(fa[c][a:p0 + 2501]); m = p0 - a  # m = index of the cytosine
            w2k.append(seq[max(m - 1000, 0):m + 1000]); wide.append((seq, m))
        out[s:s + len(sl), :nk] = np.concatenate([B.kmer_frequencies(w2k, k) for k in range(1, kmax + 1)], axis=1)
        for r, (seq, m) in enumerate(wide):
            for j, h in enumerate((100, 500, 2500)):  # windows 200 bp, 1 kb, 5 kb centred on the cytosine
                out[s + r, nk + 2 * j:nk + 2 * j + 2] = gc_oe(seq[max(m - h, 0):m + h])
        print(f"composition step {s + len(sl)}/{len(U)}", flush=True)
    np.save(path, out)
    return out


def comp_selfcheck(C, kmax):
    kmax = 5 if FEAT == "c1370" else kmax
    assert np.isfinite(C).all()
    s1 = C[:, :4].sum(1)
    assert np.mean(np.abs(s1 - 1) < 1e-3) > 0.99, "1-mer frequencies must sum to 1"
    assert C.shape[1] == sum(4 ** k for k in range(1, kmax + 1)) + 6


# ------------------------------------------------------------------ per-fold PCA (fitted on training chromosomes only)
def pca_fold(arm, store, U, f, dim, n_fit, cache_dir):
    """(mean, V) of a PCA fitted on <= n_fit rows of the universe drawn from training chromosomes of fold f; None if D <= dim. Cached."""
    if store.dim <= dim:
        return None
    p = cache_dir / f"pca_{arm}_d{dim}_n{n_fit}_N{len(U)}_f{f}.npz"
    if p.exists():
        z = np.load(p); return z["mean"], z["V"]
    cand = np.flatnonzero(U.fold.to_numpy() != f)
    rows = np.sort(np.random.default_rng(1000 + f).choice(cand, min(n_fit, len(cand)), replace=False))
    assert (U.fold.to_numpy()[rows] != f).all()  # leakage guard: no test-chromosome row in the fit
    Xfit = store.load(U.cpg_idx.to_numpy()[rows])
    import torch  # shortcut: randomized top-`dim` PCA (torch.pca_lowrank, niter=4) instead of the exact D x D eigh of B.pca_fit (15360-d Sei: hours per fold)
    torch.manual_seed(17)
    Xt = torch.from_numpy(Xfit); m = Xt.mean(0)
    V = torch.pca_lowrank(Xt - m, q=dim + 32, center=False, niter=4)[2][:, :dim].numpy()
    mean = m.numpy()
    np.savez(p, mean=mean, V=V)
    return mean, V


class _Arr:
    """In-memory stand-in for EmbeddingStore (dim, load(cpg_ids)) over a matrix with rows in universe order, as pca_fold needs."""
    def __init__(self, C, U):
        self.C, self.ids, self.dim = C, U.cpg_idx.to_numpy(), C.shape[1]

    def load(self, q):
        return self.C[np.searchsorted(self.ids, q)]


def comp_design(C, U, f, dim, n_fit, cache_dir, rows=None):
    """Composition design matrix (all universe rows, or `rows`) for outer fold f. k4: C unchanged. c1370: what a 1,370-wide representation gets, PCA-`dim` fitted on training chromosomes."""
    X = C if rows is None else C[rows]
    return X if FEAT == "k4" else project(X, pca_fold("composition_c1370", _Arr(C, U), U, f, dim, n_fit, cache_dir))


def project(X, mp):
    return X if mp is None else B.pca_transform(X, *mp)


# ------------------------------------------------------------------ probes: one outer fold of the frozen protocols
def ridge_fold(X, Y, fold, f, alphas=cp.RIDGE_ALPHAS):
    """cp.ridge_blocked_cv restricted to outer fold f (scaler on train, inner leave-one-fold-out alpha, exact Gram). Returns OOF for rows of fold f."""
    Y = np.asarray(Y, np.float64).reshape(len(X), -1)
    te = np.flatnonzero(fold == f); tr_folds = [g for g in np.unique(fold) if g != f]
    tr_rows = {g: np.flatnonzero(fold == g) for g in tr_folds}
    mu, sd = cp._std_stats(X, np.concatenate(list(tr_rows.values())))
    xs = {g: cp._scaled(X, tr_rows[g], mu, sd) for g in tr_folds}
    suff = {g: cp._Suff(xs[g], Y[tr_rows[g]]) for g in tr_folds}
    sse = np.zeros((len(alphas), Y.shape[1]))
    for g in tr_folds:
        s = None
        for h in tr_folds:
            if h != g:
                s = suff[h] if s is None else s + suff[h]
        mx, my, Ws = cp._ridge_paths(s, alphas)
        for ai, W in enumerate(Ws):
            sse[ai] += ((Y[tr_rows[g]] - ((xs[g] - mx) @ W + my)) ** 2).sum(0)
    best = np.array([max(a for a, v in zip(alphas, sse[:, t]) if v == sse[:, t].min()) for t in range(Y.shape[1])])
    s = None
    for g in tr_folds:
        s = suff[g] if s is None else s + suff[g]
    mx, my, Ws = cp._ridge_paths(s, alphas)
    xte = cp._scaled(X, te, mu, sd)
    oof = np.stack([(xte - mx) @ Ws[alphas.index(best[t])][:, t] + my[t] for t in range(Y.shape[1])], axis=1)
    return te, oof, best


def logit_fold(X, y, fold, f, Cs=(1e-3, 1e-2, 1e-1, 1.0, 10.0), max_iter=10000):
    """EWAS-v3 protocol for outer fold f: L2 logistic, C by mean inner AUROC (leave-one-train-fold-out, scaler per partition, ties -> smaller C)."""
    import warnings

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    folds = [g for g in np.unique(fold) if g != f]

    def fit(tr, C):
        sc = StandardScaler().fit(X[tr].astype(np.float64))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=C, max_iter=max_iter, random_state=17).fit(sc.transform(X[tr]), y[tr])
        return lambda rows: m.decision_function(sc.transform(X[rows]))
    inner = {C: np.nanmean([auroc_binary(y[fold == g], fit(np.flatnonzero((fold != f) & (fold != g)), C)(np.flatnonzero(fold == g)))
                            for g in folds]) for C in Cs}
    best = min(C for C in Cs if inner[C] == max(inner.values()))
    te = np.flatnonzero(fold == f)
    return te, fit(np.flatnonzero(fold != f), best)(te), best


def boot():
    return BlockBootstrap(np.array(sorted(M.CHROMS)), 1000, 17)


def stat_ci(bb, chrom, fn):
    """(point, lo, hi, replicates) of fn(weights) under the shared chromosome bootstrap."""
    rep = bb.replicates(fn, block_index(chrom, bb.names))
    lo, hi = percentile_ci(rep)
    return float(fn(np.ones(len(chrom)))), lo, hi, rep


def r2_ci(bb, y, p, chrom):
    return stat_ci(bb, chrom, lambda w: weighted_r2(y, p, w))


def selfcheck():
    """ridge_fold must reproduce cp.ridge_blocked_cv; logit_fold must separate a separable problem."""
    rng = np.random.default_rng(0); n = 1000
    X = rng.normal(size=(n, 6)); fold = rng.integers(0, 5, n); Y = X[:, :2] @ [1.0, -2.0] + rng.normal(size=n)
    ref = cp.ridge_blocked_cv(X, Y, fold)["oof"][:, 0]
    te, oof, _ = ridge_fold(X, Y, fold, 2)
    assert np.allclose(ref[te], oof[:, 0]), "ridge_fold deviates from cp.ridge_blocked_cv"
    y = (X[:, 0] + 0.1 * rng.normal(size=n) > 0).astype(int)
    te, s, _ = logit_fold(X, y, fold, 1)
    assert auroc_binary(y[te], s) > 0.95
    print("selfcheck ok", flush=True)
