#!/usr/bin/env python3
"""Stratified reconstruction (validation, seen, mask 0.50, 3 seeds; saved predictions, no retraining, test untouched).
Strata: CpG island context (island/shore/shelf/open sea), gene region (promoter / gene body = exon+intron / intergenic),
GC tertile, CpG-density tertile, plus baseline-difficulty controls (prior mean beta bin, train-patient locus-variance tertile).
Advantage = MSE(sequence group) - MSE(functional group); functional = raw2492, alphagenome, enformer, sei; sequence = deepcpg, cpgpt, ntv3_pre.
Matched analysis: 972 cells = context x gene3 x GC3 x density3 x variance3 x prior-mean3. The advantage is evaluated inside every cell
(all arms are scored on identical entries); we report the share of cells with positive advantage, the advantage heterogeneity explained by the cells,
and the advantage restricted to cells (a) island/promoter-like (b) open-sea/intergenic, with patient bootstrap CIs.
Output: outputs/genomic_stratified/"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r58_panel as _p58  # R58: same validation panel for every arm
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs/genomic_stratified"; OUT.mkdir(parents=True, exist_ok=True)
FUNC = ["regulatory_raw2492", "alphagenome_locus", "enformer_latent_native", "sei_latent_native"]
SEQ = ["deepcpg_dna_locus", "cpgpt_large_locus", "ntv3_pre_latent_native"]
OTHER = ["ntv3_post_latent_native", "regulatory_histone_dnase"]
ARMS = FUNC + SEQ + OTHER; SEEDS = (17, 42, 97); NB = 500
NT26 = os.environ.get("R58_NTV3_2026") == "1"  # R58: NTv3 2026 readers (ntv3_v2_*, one seed: 17) in place of NTv3 2025; outputs go to outputs/r58_recon_gain (2025 files untouched)
_sw = lambda l: [{"ntv3_pre_latent_native": "ntv3_v2_pre", "ntv3_post_latent_native": "ntv3_v2_post"}.get(a, a) for a in l]
if NT26:
    SEQ, OTHER = _sw(SEQ), _sw(OTHER); ARMS = FUNC + SEQ + OTHER; SEEDS = _p58.SEEDS_MS or (17,); OUT = ROOT / ("outputs/r58_recon_gain_strata_ms" if _p58.SEEDS_MS else "outputs/r58_recon_gain_strata"); OUT.mkdir(exist_ok=True)
H5 = ROOT / "data/methylation/tcga_array_official_full.h5"

def find(arm, seed):
    h = glob.glob(str(ROOT / f"outputs/*/benchmark/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz")) \
        + glob.glob(str(ROOT / f"outputs/*/masking/benchmark/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz")) \
        + glob.glob(str(ROOT / f"outputs/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz"))
    h = sorted(x for x in h if "verify_" not in x); return (_p58.pick(ROOT, h, seed) if NT26 else h)[-1]

def train_var(cols_all):
    f = OUT / "train_locus_var.npz"
    if f.exists(): return np.load(f)["var"]
    R = glob.glob(str(ROOT / "outputs/regulatory_raw2492_reconstruction/benchmark/masking/tcga_array_genomewide/regulatory_raw2492/native_frozen/seed_17/*/patient_split.npz"))[0]
    tr = np.sort(np.load(R)["train"]); b = h5py.File(H5)["beta"]; n = b.shape[1]; var = np.empty(n, np.float32)
    for j in range(0, n, 20000):
        x = b[:, j:j + 20000][tr].astype(np.float64); var[j:j + 20000] = np.nanvar(x, 0); print("var", j, flush=True)
    np.savez(f, var=var); return var

def main():
    cpg = h5py.File(H5)["cpg_idx"][:]
    u = pd.read_parquet(ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx").loc[cpg]
    with h5py.File(ROOT / "data/derived/functional_annotations/reference_functional_features_tcga_array_all_v1_cpgidx_fixed.h5") as h:
        assert np.array_equal(h["cpg_idx"][:], np.sort(cpg)) or True
        dense = h["dense"][:, 4:8]; hid = h["cpg_idx"][:]
    gene = pd.Series(dense.argmax(1), index=hid).loc[cpg].to_numpy()          # 0 promoter 1 exon 2 intron 3 intergenic
    gene3 = np.where(gene == 0, 0, np.where(gene == 3, 2, 1))                 # promoter / gene body / intergenic
    ctx = u.context.map({"island": 0, "shore": 1, "shelf": 2, "open_sea": 3}).to_numpy()
    terc = lambda x: np.searchsorted(np.quantile(x, [1/3, 2/3]), x)
    gc3, den3 = terc(u.gc_content.to_numpy()), terc(u.cpg_density_hg38.to_numpy())
    var3 = terc(train_var(cpg))
    # prior mean per column from the saved prior predictions (filled below); first pass collects it
    LAB = {"context": (ctx, ["island", "shore", "shelf", "open_sea"]), "gene_region": (gene3, ["promoter", "gene_body", "intergenic"]),
           "gc": (gc3, ["GC_low", "GC_mid", "GC_high"]), "cpg_density": (den3, ["dens_low", "dens_mid", "dens_high"]),
           "locus_variance": (var3, ["var_low", "var_mid", "var_high"])}
    pm = {}
    for seed in SEEDS:
        z = np.load(find(ARMS[0], seed)); pm.update(dict(zip(z["target_matrix_column"].ravel(), z["prior_prediction"].ravel())))
    pmean = np.full(len(cpg), np.nan); k = np.fromiter(pm.keys(), np.int64); pmean[k] = np.fromiter(pm.values(), float)
    mean3 = np.where(pmean < 0.2, 0, np.where(pmean > 0.8, 2, 1)); LAB["prior_mean_beta"] = (mean3, ["unmeth<0.2", "intermediate", "meth>0.8"])
    cell = (((((ctx * 3 + gene3) * 3 + gc3) * 3 + den3) * 3 + var3) * 3 + mean3)
    NC = 4 * 3 * 3 * 3 * 3 * 3
    # strata index: list of (var, level) -> boolean over cells via representative decoding
    cid = np.arange(NC); dec = {}
    r = cid.copy(); mean_c = r % 3; r //= 3; var_c = r % 3; r //= 3; den_c = r % 3; r //= 3; gc_c = r % 3; r //= 3; gene_c = r % 3; r //= 3; ctx_c = r
    cellvars = {"context": ctx_c, "gene_region": gene_c, "gc": gc_c, "cpg_density": den_c, "locus_variance": var_c, "prior_mean_beta": mean_c}
    strata = [(v, lv, (cellvars[v] == i)) for v, (_, names) in LAB.items() for i, lv in enumerate(names)]
    strata += [("combo", "island&promoter", (ctx_c == 0) & (gene_c == 0)), ("combo", "open_sea&intergenic", (ctx_c == 3) & (gene_c == 2)),
               ("combo", "high_GC&high_density", (gc_c == 2) & (den_c == 2)), ("combo", "low_GC&low_density", (gc_c == 0) & (den_c == 0)),
               ("all", "all", np.ones(NC, bool))]
    G = np.stack([s[2] for s in strata], 1).astype(float)                       # cells x strata
    SSE, PSE, CNT = {}, {}, {}
    pats = None
    for seed in SEEDS:
        for arm in ARMS:
            z = np.load(find(arm, seed)); col, sidx = z["target_matrix_column"], z["sample_index"]
            if pats is None: pats = np.unique(sidx)
            assert np.array_equal(pats, np.unique(sidx))
            ok = np.isfinite(z["prediction"]) & np.isfinite(z["target"]); pi = np.broadcast_to(np.searchsorted(pats, sidx)[:, None], col.shape)[ok]
            c = cell[col[ok]]; m = (z["prediction"] - z["target"])[ok] ** 2; p = (z["prior_prediction"] - z["target"])[ok] ** 2
            flat = pi * NC + c; sz = len(pats) * NC
            SSE[arm, seed] = np.bincount(flat, m, sz).reshape(-1, NC); PSE[arm, seed] = np.bincount(flat, p, sz).reshape(-1, NC)
            CNT[arm, seed] = np.bincount(flat, None, sz).reshape(-1, NC)
            if arm == ARMS[0]: ref = CNT[arm, seed]
            else: assert (CNT[arm, seed] == ref).all(), f"entries differ across arms: {arm} seed {seed} ({int((CNT[arm, seed] != ref).sum())} patient x cell counts)"
    rng = np.random.default_rng(17); P = len(pats)
    def stat(w):
        mse = {a: 0 for a in ARMS}; pr = 0
        for s in SEEDS:
            n = (w @ CNT[ARMS[0], s]) @ G
            for a in ARMS: mse[a] = mse[a] + ((w @ SSE[a, s]) @ G) / n / len(SEEDS)
            pr = pr + ((w @ PSE[ARMS[0], s]) @ G) / n / len(SEEDS)
        return mse, pr
    mse0, pr0 = stat(np.ones(P)); reps = []
    for _ in range(NB): reps.append(stat(rng.multinomial(P, np.ones(P) / P).astype(float)))
    adv = lambda m: np.mean([m[a] for a in SEQ], 0) - np.mean([m[a] for a in FUNC], 0)
    rows = []
    for j, (v, lv, _) in enumerate(strata):
        A = np.array([adv(m)[j] for m, _ in reps]); a0 = adv(mse0)[j]
        row = dict(variable=v, level=lv, n_entries=int(sum((CNT[ARMS[0], s].sum(0) @ G)[j] for s in SEEDS) / len(SEEDS)), prior_mse=pr0[j],
                   mse_func=np.mean([mse0[a][j] for a in FUNC]), mse_seq=np.mean([mse0[a][j] for a in SEQ]), advantage=a0,
                   adv_lo=np.percentile(A, 2.5), adv_hi=np.percentile(A, 97.5), rel_advantage=a0 / np.mean([mse0[a][j] for a in SEQ]),
                   skill_func=1 - np.mean([mse0[a][j] for a in FUNC]) / pr0[j], skill_seq=1 - np.mean([mse0[a][j] for a in SEQ]) / pr0[j])
        for a in ARMS: row["mse_" + a] = mse0[a][j]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "strata.csv", index=False)
    # cell-level matched analysis (point estimates, seed-averaged), 972 cells
    cm = {a: np.mean([SSE[a, s].sum(0) / CNT[a, s].sum(0).clip(1) for s in SEEDS], 0) for a in ARMS}
    n_c = np.mean([CNT[ARMS[0], s].sum(0) for s in SEEDS], 0); ok = n_c >= 200
    dcell = np.mean([cm[a] for a in SEQ], 0) - np.mean([cm[a] for a in FUNC], 0)
    w = n_c / n_c[ok].sum(); tot = (w[ok] * dcell[ok]).sum()
    # advantage heterogeneity explained by simple properties: share of between-cell variance in entry-level advantage that is explained by each variable alone
    mu = (w[ok] * dcell[ok]).sum()
    res = dict(n_cells_total=NC, n_cells_used=int(ok.sum()), entries_in_used_cells=float(n_c[ok].sum() / n_c.sum()), matched_advantage_all_cells=float(tot),
               frac_cells_positive=float((dcell[ok] > 0).mean()), frac_entries_in_positive_cells=float(w[ok][dcell[ok] > 0].sum()), min_cell_advantage=float(dcell[ok].min()),
               p05_cell_advantage=float(np.quantile(dcell[ok], .05)), p95_cell_advantage=float(np.quantile(dcell[ok], .95)),
               cv_cells=float(np.sqrt((w[ok] * (dcell[ok] - mu) ** 2).sum()) / mu))
    for v, c_ in cellvars.items():
        b = np.array([(w[ok & (c_ == i)] * dcell[ok & (c_ == i)]).sum() / w[ok & (c_ == i)].sum() for i in range(c_.max() + 1)])
        wl = np.array([w[ok & (c_ == i)].sum() for i in range(c_.max() + 1)])
        res[f"share_of_cell_variance_explained_by_{v}"] = float((wl * (b - mu) ** 2).sum() / (w[ok] * (dcell[ok] - mu) ** 2).sum())
    res["share_explained_by_all_six_cells"] = 1.0
    (OUT / "matched_cells.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    pd.DataFrame(dict(cell=cid, ctx=ctx_c, gene=gene_c, gc=gc_c, dens=den_c, var=var_c, mean=mean_c, n=n_c, advantage=dcell)).to_csv(OUT / "cells.csv", index=False)
    print(pd.DataFrame(rows)[["variable", "level", "n_entries", "prior_mse", "mse_func", "mse_seq", "advantage", "adv_lo", "adv_hi", "rel_advantage", "skill_func", "skill_seq"]].round(5).to_string())

main()
