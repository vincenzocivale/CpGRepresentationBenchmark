#!/usr/bin/env python3
"""R46: which groups of functional readouts do the methylation-relevant parts of S2F representations align with? (descriptive; nothing is retrained)

Targets, on the R25/R41/R44 CpGs (valid, 405,786), frozen chromosome folds, ridge with inner-CV penalty, probes on PCA-512 / PCA-128 reductions:
  T1 mean beta R2 | T2 SD: R2 of embedding alone and increment over the measured-mean baseline (R41) | T3 co-variation loadings (R19; raw and /SD):
  mean R2 and mean increment over the mean / mu(1-mu) / SD baseline (R44), over the 10 PCs.
Part (a): per arm, ridge from the measured peak features of a track group G (raw2492 columns; groups.json) to the arm's PCA-128; penalty by inner CV
  within the training chromosomes; P_G = out-of-fold projection (training rows: inner-fold models, test rows: model on all training folds); T1-T3 probed from P_G.
  References: full PCA-512 (self-check vs R25/R41/R44) and PCA-128, all-chromatin projection, measured features probed directly, size-matched random track subsets (5 draws per size).
Part (b): the models' own predicted readouts (functional stores) grouped by assay; PCA (<=128) within the group, only / leave-one-group-out / size-matched random.
No TCGA test split and no test-patient file is read (this script imports neither state_info_cohort nor the cohort readers).
  python scripts/hal/r46_group_alignment.py prep|direct|a|b|summarise [--smoke] [--arms ...] [--store enformer|alphagenome]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import state_info_common as S

OUT = None
ALPHAS = tuple(10.0 ** k for k in range(-1, 7))  # shortcut: wider than R25's (1e-2..1e4) for projections / direct probes because standardised sparse peak features want more shrinkage; P_G probes keep R25's grid
ARMS_A = ["enformer_latent_native", "alphagenome_locus", "ntv3_post_latent_native", "sei_latent_native", "cpgpt_large_locus", "ntv3_pre_latent_native"]
TARGETS = ("T1_mean", "T2_sd_emb", "T2_sd_inc", "T3raw_emb", "T3raw_inc", "T3std_emb", "T3std_inc")
SIZES_DRAWS = 5
GROUPS = ["assay:histone", "assay:dnase", "mark:H3K4me3", "mark:H3K27ac", "mark:H3K4me1", "mark:H3K36me3", "mark:H3K27me3", "mark:H3K9me3",
          "class:active_promoter_enhancer", "class:transcribed", "class:repressive"]


# ------------------------------------------------------------------ data
class D:  # shared data, rows = valid CpGs sorted by fold (folds are contiguous slices)
    pass


def setup(smoke):
    d = D(); U = S.universe(smoke); ok = U.valid.to_numpy(); vi = np.flatnonzero(ok); fv0 = U.fold.to_numpy()[vi]
    o = np.argsort(fv0, kind="stable"); d.U, d.o, d.rows = U, o, vi[o]; d.fv = fv0[o]; d.n = len(vi)
    d.chrom = U.chrom.to_numpy()[d.rows]; d.ids = U.cpg_idx.to_numpy()[d.rows]
    d.sl = [slice(np.searchsorted(d.fv, g), np.searchsorted(d.fv, g, side="right")) for g in range(5)]
    mu, sd = U["mean"].to_numpy()[d.rows], U.sd.to_numpy()[d.rows]
    V = np.load(S.OUT / ("smoke" if smoke else "") / "r19" / "loadings.npz")["V"][d.rows].astype(np.float64)
    assert (sd > 0).all() and np.isfinite(V).all()
    d.Y = np.c_[mu, sd, V, V / sd[:, None]]  # 22 columns: T1, T2, T3 raw (10), T3 std (10)
    if not smoke:
        assert d.n == 405786, d.n
    d.bb = S.boot(); d.od = S.outdir("r46", smoke); d.smoke = smoke
    return d


def gbt_baseline(F, Y, ok, fold):
    """per fold f: (N, ncol) predictions of GBT(F) trained on the training chromosomes' valid CpGs (as r41_r40_sd_vs_mean.baseline_folds)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = {}
    for f in range(5):
        tr = ok & (fold != f); P = np.zeros((len(F), Y.shape[1]))
        for t in range(Y.shape[1]):
            P[:, t] = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=500, random_state=17).fit(F[tr], Y[tr, t]).predict(F)
        out[f] = P
    return out


def baselines(d):
    """B[f]: (n, 21) baseline predictions for columns 1..21 of Y (SD: GBT on mu, mu(1-mu), R41; loadings: GBT on mu, mu(1-mu), SD, R44), rows as d.rows."""
    p = d.od / "base.npz"
    if p.exists():
        z = np.load(p); return {f: z[str(f)].astype(np.float64) for f in range(5)}
    U = d.U; ok = U.valid.to_numpy(); mu, sd = U["mean"].to_numpy(), U.sd.to_numpy(); fold = U.fold.to_numpy()
    B41 = gbt_baseline(np.c_[mu, mu * (1 - mu)], sd[:, None], ok, fold)
    if d.smoke:
        V = np.load(S.OUT / "smoke" / "r19" / "loadings.npz")["V"].astype(np.float64)
        Y20 = np.c_[V, np.where(ok[:, None], V / np.where(ok, sd, 1)[:, None], np.nan)]
        B44 = gbt_baseline(np.c_[mu, mu * (1 - mu), sd], Y20, ok, fold)
        B44 = {f: B44[f][ok][d.o] for f in range(5)}
    else:  # R44's saved baseline (rows = valid CpGs in universe order)
        z = np.load(S.OUT / "r44" / "baseline_oof.npz"); B44 = {f: z[str(f)][d.o] for f in range(5)}
    B = {f: np.c_[B41[f][d.rows], B44[f]].astype(np.float32) for f in range(5)}
    np.savez(p, **{str(f): B[f] for f in B})
    return {f: B[f].astype(np.float64) for f in range(5)}


def r2ci(bb, y, p, chrom):
    """(point, replicates) of R2 under the shared chromosome bootstrap (per-chromosome sums, as state_info_cohort.r2_ci_chrom)."""
    blk = S.block_index(chrom, bb.names); nb = len(bb.names)
    sums = np.stack([np.bincount(blk, v, nb) for v in (np.ones(len(y)), y, y * y, (y - p) ** 2)], 1)
    r2 = lambda m: 1 - (m @ sums)[..., 3] / ((m @ sums)[..., 2] - (m @ sums)[..., 1] ** 2 / (m @ sums)[..., 0])
    return float(r2(np.ones(nb))), r2(bb.mult)


def base_reps(d, B):
    base = np.zeros((d.n, 21))
    for f in range(5):
        base[d.sl[f]] = B[f][d.sl[f]]
    return [r2ci(d.bb, d.Y[:, j + 1], base[:, j], d.chrom) for j in range(21)]


def score(d, emb, res, rb):
    """emb (n,22) OOF predictions of the embedding-alone probe, res (n,21) OOF baseline+residual probe; rb = base_reps. -> {target: (value, lo, hi)}"""
    e = [r2ci(d.bb, d.Y[:, j], emb[:, j], d.chrom) for j in range(22)]
    r = [r2ci(d.bb, d.Y[:, j + 1], res[:, j], d.chrom) for j in range(21)]
    comb = lambda L: (np.mean([x[0] for x in L]), np.mean([x[1] for x in L], 0))
    inc = lambda a, b: (np.mean([r[j][0] - rb[j][0] for j in range(a, b)]), np.mean([r[j][1] - rb[j][1] for j in range(a, b)], 0))
    T = {"T1_mean": e[0], "T2_sd_emb": e[1], "T2_sd_inc": inc(0, 1), "T3raw_emb": comb(e[2:12]), "T3raw_inc": inc(1, 11), "T3std_emb": comb(e[12:22]), "T3std_inc": inc(11, 21)}
    return {k: (v[0], *np.percentile(v[1], [2.5, 97.5])) for k, v in T.items()}


def probe(d, P, f, T, emb, res, B):
    """one outer fold of the R25 ridge probe (inner-CV penalty) from P on [Y | Y(1:) - B] jointly (alpha per output column); fills emb / res for fold f rows."""
    te, o, _ = S.ridge_fold(P, T, d.fv, f)
    emb[te] = o[:, :22]; res[te] = B[f][te] + o[:, 22:]


# ------------------------------------------------------------------ ridge from sufficient statistics (shared Gram of all 2,492 tracks)
def master(d, X):
    """per-fold raw sufficient stats of X (n, 2492): n, sum x, X'X (binary features: exact), and X'T, sum T, T'T for T = [Y | Y(1:) - B^f] per outer fold f."""
    p = d.od / "master.npz"
    if p.exists():
        return dict(np.load(p))
    t0 = time.time(); B = baselines(d); P = X.shape[1]
    m = dict(n=np.array([s.stop - s.start for s in d.sl], np.float64), sx=np.zeros((5, P)), xtx=np.zeros((5, P, P)))
    for g, s in enumerate(d.sl):
        for a in range(s.start, s.stop, 20000):
            xc = X[a:min(a + 20000, s.stop)]; m["sx"][g] += xc.sum(0, dtype=np.float64); m["xtx"][g] += (xc.T @ xc).astype(np.float64)  # float32 matmul, exact for 0/1
        print(f"master gram step {g + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    for f in range(5):
        T = np.c_[d.Y, d.Y[:, 1:] - B[f]]; m[f"xtt{f}"] = np.stack([X[s].T.astype(np.float64) @ T[s] for s in d.sl]); m[f"st{f}"] = np.stack([T[s].sum(0) for s in d.sl])
        m[f"tt{f}"] = np.stack([(T[s] ** 2).sum(0) for s in d.sl])
    np.savez(p, **m)
    return m


def fit_stats(n, sx, xtx, st, xtt, tt, cols, f, alphas=ALPHAS):
    """Ridge T ~ X[:, cols] (features standardised on the outer-training folds, centred ridge, penalty per output by leave-one-training-fold-out SSE; ties -> larger).
    Returns (m0, s0, final, inner, bi): final = model on all training folds, inner[g] = model on the training folds without g (same penalties); model = (mx, my, W)."""
    c = np.asarray(cols); folds = [g for g in range(5) if g != f]; ix = np.ix_(c, c)
    ntr = n[folds].sum(); m0 = sx[folds][:, c].sum(0) / ntr
    s0 = np.sqrt(np.maximum(np.stack([np.diag(xtx[g])[c] for g in folds]).sum(0) / ntr - m0 ** 2, 0)); s0[s0 == 0] = 1.0
    Z = {}
    for g in folds:
        sxc = sx[g][c]; ss = (sxc - n[g] * m0) / s0
        Z[g] = (n[g], ss, (xtx[g][ix] - np.outer(sxc, m0) - np.outer(m0, sxc) + n[g] * np.outer(m0, m0)) / np.outer(s0, s0), st[g], (xtt[g][c] - np.outer(m0, st[g])) / s0[:, None], tt[g])

    def paths(gs):
        N, ss, xx, sy, xy, _ = (sum(Z[g][i] for g in gs) for i in range(6)); mx, my = ss / N, sy / N
        lam, Q = np.linalg.eigh(xx - N * np.outer(mx, mx)); qty = Q.T @ (xy - N * np.outer(mx, my)); lam = np.maximum(lam, 0)
        return mx, my, [Q @ (qty / (lam[:, None] + a)) for a in alphas]

    def sse(g, mx, my, Ws):
        ng, ss, xx, sy, xy, t2 = Z[g]
        cc = t2 - 2 * my * sy + ng * my ** 2; b = xy - np.outer(mx, sy) - np.outer(ss, my) + ng * np.outer(mx, my); A = xx - np.outer(ss, mx) - np.outer(mx, ss) + ng * np.outer(mx, mx)
        return np.stack([cc - 2 * (W * b).sum(0) + (W * (A @ W)).sum(0) for W in Ws])

    pa = {g: paths([h for h in folds if h != g]) for g in folds}; tot = sum(sse(g, *pa[g]) for g in folds)
    bi = np.array([max(i for i in range(len(alphas)) if tot[i, j] == tot[:, j].min()) for j in range(tot.shape[1])])
    pick = lambda Ws: np.stack([Ws[bi[j]][:, j] for j in range(len(bi))], 1)
    mx, my, Ws = paths(folds)
    return m0, s0, (mx, my, pick(Ws)), {g: (pa[g][0], pa[g][1], pick(pa[g][2])) for g in folds}, bi


def apply_model(X, cols, m0, s0, model, chunk=20000):
    mx, my, W = model; Wp = W / s0[:, None]; b = my - ((m0 / s0) + mx) @ W
    return np.concatenate([X[a:a + chunk][:, cols].astype(np.float64) @ Wp + b for a in range(0, len(X), chunk)]) if len(X) else np.zeros((0, W.shape[1]))


def named_sets(smoke):
    g = json.load(open(S.ROOT / "outputs/featuregroup_v1/groups.json"))["groups"]
    sets = {k: np.array(sorted(g[k])) for k in GROUPS}; sets["all_chromatin"] = np.arange(2492)
    rand = {}
    for size in sorted({len(v) for v in g_sizes(sets)}):
        for k in range(SIZES_DRAWS):
            rand[f"rand{size}:d{k}"] = np.sort(np.random.default_rng(46_000 + size * 10 + k).choice(2492, size, replace=False))
    return sets, rand


def g_sizes(sets):
    return [v for k, v in sets.items() if k != "all_chromatin"]


COLS = ["part", "arm", "kind", "name", "size", "draw", "target", "value", "ci_lo", "ci_hi", "alpha_median", "alpha_at_max", "group"]


def append(path, rows):
    pd.DataFrame(rows).reindex(columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)


def todo(path, names):
    done = set(pd.read_csv(path, usecols=["name"]).name) if path.exists() else set()
    return [n for n in names if n not in done]


def emit(path, part, arm, kind, name, size, draw, sc, **extra):
    append(path, [dict(part=part, arm=arm, kind=kind, name=name, size=size, draw=draw, target=k, value=v[0], ci_lo=v[1], ci_hi=v[2], **extra) for k, v in sc.items()])


def unique_sets(sets):
    """dedupe identical column sets (mark:H3K36me3 == class:transcribed, mark:DNase == assay:dnase): returns {canonical name: [aliases]}"""
    seen = {}
    for k, v in sets.items():
        seen.setdefault(tuple(v.tolist()), []).append(k)
    return {v[0]: v for v in seen.values()}


# ------------------------------------------------------------------ modes
def mode_direct(d, a):
    X = S.load_store("regulatory_raw2492").load(d.ids); m = master(d, X); B = baselines(d); rb = base_reps(d, B); sets, rand = named_sets(a.smoke)
    allsets = {**sets, **rand}; uniq = unique_sets(allsets); path = d.od / "a_direct.csv"; names = todo(path, list(uniq)); t0 = time.time()
    if a.smoke:
        sel_check_direct(d, X, m, B)
    for i, name in enumerate(names):
        cols = allsets[name]; emb = np.full((d.n, 22), np.nan); res = np.full((d.n, 21), np.nan)
        for f in range(5):
            m0, s0, fin, _, bi = fit_stats(m["n"], m["sx"], m["xtx"], m[f"st{f}"], m[f"xtt{f}"], m[f"tt{f}"], cols, f)
            o = apply_model(X[d.sl[f]], cols, m0, s0, fin); emb[d.sl[f]] = o[:, :22]; res[d.sl[f]] = B[f][d.sl[f]] + o[:, 22:]
        kind = "random" if name.startswith("rand") else "group"; sc = score(d, emb, res, rb)
        for nm in uniq[name]:
            emit(path, "a", "measured", kind, nm, len(cols), int(nm.split(":d")[1]) if kind == "random" else -1, sc)
        print(f"direct step {i + 1}/{len(names)} {name} ({time.time() - t0:.0f}s)", flush=True)


def sel_check_direct(d, X, m, B):
    """fit_stats must reproduce S.ridge_fold on the same standardised features and alphas (up to the tie-breaking rule, which is identical)."""
    cols = np.arange(0, 2492, 61); f = 2; T = np.c_[d.Y, d.Y[:, 1:] - B[f]]
    te, o, _ = S.ridge_fold(X[:, cols], T, d.fv, f, alphas=ALPHAS)
    m0, s0, fin, _, _ = fit_stats(m["n"], m["sx"], m["xtx"], m[f"st{f}"], m[f"xtt{f}"], m[f"tt{f}"], cols, f)
    mine = apply_model(X[d.sl[f]], cols, m0, s0, fin); dmax = np.abs(mine - o).max(); print("SELFCHECK fit_stats vs S.ridge_fold: max |diff|", dmax, flush=True)
    assert dmax < 1e-6, dmax


def full_refs(d, arm, store, X, B, rb, T, a, cache):
    """full PCA-512 (self-check) and PCA-128 probes; returns Z128 per fold (rows sorted by fold) and the rows."""
    wide = store.dim > a.pca_dim; emb512 = np.full((d.n, 22), np.nan); res512 = emb512[:, :21].copy(); emb128, res128 = emb512.copy(), res512.copy(); Z128 = {}
    for f in range(5):
        Z512 = S.project(X, S.pca_fold(arm, store, d.U, f, a.pca_dim, a.n_fit, cache))
        probe(d, Z512, f, T[f], emb512, res512, B)
        if wide:
            Z = Z512[:, :a.small_dim]
        else:  # D <= 512 (CpGPT branch): its own PCA-128 (cached under r46), or the embedding itself if D <= 128
            Z = S.project(X, S.pca_fold(arm, store, d.U, f, a.small_dim, a.n_fit, d.od))
        Z128[f] = np.ascontiguousarray(Z, dtype=np.float32); probe(d, Z128[f], f, T[f], emb128, res128, B); print(arm, f"refs step {f + 1}/5", flush=True)
    return score(d, emb512, res512, rb), score(d, emb128, res128, rb), Z128


def selfcheck_full(arm, sc):
    """full PCA-512 probes reproduce R25 (T1), R41 (T2 increment), R44 (T3 increments), tolerance 0.005."""
    r25 = pd.read_csv(S.OUT / "r25" / f"arm_{arm}.csv"); r41 = pd.read_csv(S.OUT / "r41" / f"arm_{arm}.csv"); r44 = pd.read_csv(S.OUT / "r44" / f"arm_{arm}.csv")
    ref = {"T1_mean": r25[(r25.target == "mean_beta") & (r25.variant == "embedding") & (r25.metric == "r2")].value.iloc[0],
           "T2_sd_inc": r41[(r41.target == "sd") & (r41.variant == "resid") & (r41.metric == "r2_increment_over_baseline")].value.iloc[0]}
    for ts in ("raw", "std"):
        ref[f"T3{ts}_inc"] = r44[(r44.tset == ts) & (r44.variant == "resid") & (r44.metric == "increment_over_baseline") & (r44.pc.astype(str) == "mean")].value.iloc[0]
    bad = {k: (round(sc[k][0], 4), round(v, 4)) for k, v in ref.items() if abs(sc[k][0] - v) > 0.005}
    print(f"SELFCHECK {arm}:", {k: (round(sc[k][0], 4), round(v, 4)) for k, v in ref.items()}, "MISMATCH" if bad else "OK", flush=True)
    assert not bad, f"self-check failed for {arm}: {bad} (mine, reference)"


def mode_a(d, a):
    X0 = S.load_store("regulatory_raw2492").load(d.ids); m = master(d, X0); B = baselines(d); rb = base_reps(d, B); sets, rand = named_sets(a.smoke)
    T = {f: np.c_[d.Y, d.Y[:, 1:] - B[f]] for f in range(5)}
    cache = S.OUT / ("smoke" if a.smoke else "") / "r25"
    for arm in a.arms or ARMS_A:
        path = d.od / f"a_{arm}.csv"; t0 = time.time(); store = S.load_store(arm); X = store.load(d.ids)
        sc512, sc128, Z = full_refs(d, arm, store, X, B, rb, T, a, cache); del X
        if not a.smoke:
            selfcheck_full(arm, sc512)
        if not path.exists():
            emit(path, "a", arm, "ref", "full_pca512", store.dim if store.dim <= a.pca_dim else a.pca_dim, -1, sc512); emit(path, "a", arm, "ref", "full_pca128", a.small_dim, -1, sc128)
        q = Z[0].shape[1]; xt = {f: np.stack([X0[s].T.astype(np.float64) @ Z[f][s] for s in d.sl]) for f in range(5)}
        zs = {f: (np.stack([Z[f][s].sum(0, dtype=np.float64) for s in d.sl]), np.stack([(Z[f][s].astype(np.float64) ** 2).sum(0) for s in d.sl])) for f in range(5)}
        uniq = unique_sets({**sets, **rand}); names = todo(path, list(uniq))
        for i, name in enumerate(names):
            cols = ({**sets, **rand})[name]; emb = np.full((d.n, 22), np.nan); res = np.full((d.n, 21), np.nan); al = []
            for f in range(5):
                m0, s0, fin, inner, bi = fit_stats(m["n"], m["sx"], m["xtx"], zs[f][0], xt[f], zs[f][1], cols, f); al += [ALPHAS[j] for j in bi]
                P = np.empty((d.n, q), np.float32)
                for g, mod in inner.items():
                    P[d.sl[g]] = apply_model(X0[d.sl[g]], cols, m0, s0, mod)
                P[d.sl[f]] = apply_model(X0[d.sl[f]], cols, m0, s0, fin)
                probe(d, P, f, T[f], emb, res, B)
            kind = "random" if name.startswith("rand") else "group"
            sc = score(d, emb, res, rb)
            for nm in uniq[name]:  # identical column sets are fitted once and reported under every name
                emit(path, "a", arm, kind, nm, len(cols), int(nm.split(":d")[1]) if kind == "random" else -1, sc, alpha_median=float(np.median(al)), alpha_at_max=float(np.mean(np.array(al) == ALPHAS[-1])))
            print(f"{arm} sets step {i + 1}/{len(names)} {name} ({time.time() - t0:.0f}s)", flush=True)


def functional_groups(store_name):
    if store_name == "enformer_functional_native":
        t = pd.read_csv(S.ROOT / "data/external/enformer_targets_human.txt", sep="\t"); kind, name = t.description.str.split(":").str[0], t.description.str.split(":").str[1]
        hist = (kind == "CHIP") & name.str.match(r"^H[1-4]")
        G = {"dnase_atac": kind.isin(["DNASE", "ATAC"]), "histone": hist, "tf": (kind == "CHIP") & ~hist, "cage": kind == "CAGE"}
        assert sum(int(v.sum()) for v in G.values()) == len(t) == 5313
    elif store_name in ("sei_functional_native", "ntv3_post_functional_native", "ntv3_v2_post_functional_native"):  # v2: same 7,362 ids/order and group labels as v1 (R55)  # R52: groups from scripts/hal/r52_build_tracks.py
        t = pd.read_csv(S.ROOT / f"data/cache/representations/{store_name}.tracks.tsv", sep="\t"); assert (t.column.to_numpy() == np.arange(len(t))).all()
        G = {g: t.group == g for g in t.group.unique()}; assert len(t) == {"sei_functional_native": 21907, "ntv3_post_functional_native": 7362, "ntv3_v2_post_functional_native": 7362}[store_name]
    else:
        t = pd.read_csv(S.ROOT / "data/cache/representations/alphagenome_functional_native.tracks.tsv", sep="\t"); assert (t.column.to_numpy() == np.arange(len(t))).all()
        G = {"dnase_atac": t["head"].isin(["ATAC", "DNASE"]), "histone": t["head"] == "CHIP_HISTONE", "tf": t["head"] == "CHIP_TF", "cage_procap": t["head"].isin(["CAGE", "PROCAP"]), "rna_seq": t["head"] == "RNA_SEQ"}
        assert sum(int(v.sum()) for v in G.values()) == len(t) == 4430
    return {k: np.flatnonzero(v.to_numpy()) for k, v in G.items()}


def pca_cols(d, Xv, cols, f, a):
    """per-fold PCA (<=128 comps) of the z-scored tracks `cols`, fitted on <= n_fit training-chromosome rows (randomized, as S.pca_fold); returns projection of all rows."""
    import torch
    tr = np.flatnonzero(d.fv != f); rows = np.sort(np.random.default_rng(1000 + f).choice(tr, min(a.n_fit, len(tr)), replace=False)); assert (d.fv[rows] != f).all()
    Xf = Xv[rows][:, cols]; mu = Xf.mean(0); sd = Xf.std(0); sd[sd == 0] = 1.0; k = min(a.small_dim, len(cols))
    torch.manual_seed(17); V = torch.pca_lowrank(torch.from_numpy((Xf - mu) / sd), q=k + 32 if len(cols) > k + 32 else len(cols), center=False, niter=4)[2][:, :k].numpy()
    return np.concatenate([((Xv[s:s + 20000][:, cols] - mu) / sd) @ V for s in range(0, d.n, 20000)]).astype(np.float32)


def mode_b(d, a):
    name = a.store; G = functional_groups(name); store = S.load_store(name); Xv = store.load(d.ids); B = baselines(d); rb = base_reps(d, B); N = Xv.shape[1]
    T = {f: np.c_[d.Y, d.Y[:, 1:] - B[f]] for f in range(5)}; path = d.od / (f"b_{name}.csv" if not a.shard else f"shard{a.shard.split('/')[0]}_b_{name}.csv"); rng = np.random.default_rng
    sets = {"all": ("all", "all", np.arange(N), -1)}
    for g, cols in G.items():
        sets[f"only:{g}"] = ("only", g, cols, -1); sets[f"drop:{g}"] = ("drop", g, np.setdiff1d(np.arange(N), cols), -1)
        for k in range(SIZES_DRAWS):
            r = np.sort(rng(46_500 + len(cols) * 10 + k).choice(N, len(cols), replace=False)); sets[f"rand_only:{g}:d{k}"] = ("rand_only", g, r, k)
            sets[f"rand_drop:{g}:d{k}"] = ("rand_drop", g, np.setdiff1d(np.arange(N), r), k)
    names = todo(path, list(sets)); t0 = time.time()
    if a.shard:  # i/n: every n-th set (processes write separate files, concatenated afterwards; same per-set seeds)
        i0, n0 = map(int, a.shard.split("/")); names = names[i0::n0]
    for i, nm in enumerate(names):
        kind, g, cols, k = sets[nm]; emb = np.full((d.n, 22), np.nan); res = np.full((d.n, 21), np.nan)
        for f in range(5):
            probe(d, pca_cols(d, Xv, cols, f, a), f, T[f], emb, res, B)
        emit(path, "b", name, kind, nm, len(cols), k, score(d, emb, res, rb), group=g)
        print(f"{name} sets step {i + 1}/{len(names)} {nm} ({time.time() - t0:.0f}s)", flush=True)


def mode_summarise(d, a):
    fs = sorted(d.od.glob("a_*.csv")) + sorted(d.od.glob("b_*.csv")); R = pd.concat([pd.read_csv(f).assign(file=f.stem) for f in fs]); R.to_csv(d.od / "results.csv", index=False)
    lines = ["# R46 summary (value = R2 for T1 and *_emb, increment over the baseline for *_inc)\n"]
    for part in ("a", "b"):
        Rp = R[(R.part == part)]
        for arm, Ra in Rp.groupby("file"):
            lines.append(f"\n## {arm}\n")
            for tg in TARGETS:
                r = Ra[Ra.target == tg]; full = r[r.name.isin(["full_pca128", "all"])].value
                rand = r[r.kind.isin(["random", "rand_only"])].groupby("size").value.agg(["mean", "std"]) if part == "a" else None
                tb = r[r.kind.isin(["group", "only", "drop", "ref", "all"])].copy(); tb["share"] = tb.value / full.iloc[0] if len(full) else np.nan
                if part == "a" and rand is not None:
                    tb["rand_mean"] = tb["size"].map(rand["mean"]); tb["rand_sd"] = tb["size"].map(rand["std"]); tb["z_vs_rand"] = (tb.value - tb.rand_mean) / tb.rand_sd
                lines.append(f"\n### {tg}\n```\n" + tb.sort_values("value", ascending=False)[[c for c in ["kind", "name", "size", "value", "ci_lo", "ci_hi", "share", "rand_mean", "rand_sd", "z_vs_rand"] if c in tb]].round(3).to_string(index=False) + "\n```")
    (d.od / "summary.md").write_text("\n".join(lines)); print("\n".join(lines[:5]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["prep", "direct", "a", "b", "summarise"]); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--shard"); ap.add_argument("--store", default="enformer_functional_native"); ap.add_argument("--n-fit", type=int, default=60000)
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--small-dim", type=int, default=128)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.small_dim, a.n_fit = 32, 16, 3000
    S.selfcheck(); d = setup(a.smoke)
    if a.mode == "prep":
        X = S.load_store("regulatory_raw2492").load(d.ids); master(d, X); print("prep done", flush=True)
    else:
        {"direct": mode_direct, "a": mode_a, "b": mode_b, "summarise": mode_summarise}[a.mode](d, a)


if __name__ == "__main__":
    main()
