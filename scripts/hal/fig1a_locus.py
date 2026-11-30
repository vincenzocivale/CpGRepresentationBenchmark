"""Fig. 1a locus search: per-CpG training mean beta under measured ENCODE chromatin (DNase, H3K4me3, H3K27ac, H3K27me3).
Per-mark fraction = share of that mark's tracks (all biosamples; histone+DNase tracks of the 4,165-track store = the raw 2,492) overlapping the CpG.
Beta is the training-patient mean only (test split never read). CPU only, read-only. Outputs outputs/paper_state_info_v1/fig1a_locus/."""
import argparse, gzip, re
import numpy as np, pandas as pd, yaml
from scipy import sparse
import state_info_common as S
from cpg_repr_benchmark.encode_atlas.compression import TrackStore

MARKS = {"dnase": None, "h3k4me3": "H3K4me3", "h3k27ac": "H3K27ac", "h3k27me3": "H3K27me3"}
UP, DOWN, PEAK_T, GAP = 20_000, 40_000, 0.10, 400  # window = TSS-20kb..TSS+40kb in gene direction; consensus >=10% of tracks; CpG runs joined if gap <= 400 bp (CpG resolution: raw peak intervals are not in the store)
ACT = ["frac_dnase", "frac_h3k4me3", "frac_h3k27ac"]


def build_table():
    U = S.universe()
    cfg = yaml.safe_load(open(S.ROOT / "configs/regulatory_embeddings.yaml")); ts = TrackStore(S.ROOT / cfg["store"])
    Y = ts.matrix[ts.rows_for(U.cpg_idx.to_numpy())]
    inv = pd.read_csv(S.ROOT / "outputs/encode_atlas_v1/feature_inventory.csv").set_index("feature_column").reindex(np.arange(Y.shape[1]))
    ind, n = np.zeros((Y.shape[1], len(MARKS)), np.float32), []
    for j, (m, tg) in enumerate(MARKS.items()):
        sel = (inv.encode_assay == "DNase-seq") if tg is None else ((inv.encode_assay == "Histone ChIP-seq") & (inv.encode_target == tg))
        ind[sel.to_numpy(), j] = 1 / sel.sum(); n.append(int(sel.sum()))
    print("tracks per mark", dict(zip(MARKS, n)), flush=True)
    F = np.asarray((Y @ sparse.csr_matrix(ind)).todense())
    T = pd.DataFrame({"chrom": U.chrom, "pos": U.pos, "cpg_idx": U.cpg_idx, "mean_beta_train": U["mean"]})
    for j, m in enumerate(MARKS): T["frac_" + m] = F[:, j]
    cov = pd.read_parquet(S.ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx")
    T["context"] = cov.context.reindex(T.cpg_idx).to_numpy()
    return T[np.isfinite(T.mean_beta_train)].sort_values(["chrom", "pos"]).reset_index(drop=True)


def mane_genes():
    rows = []
    with gzip.open(S.ROOT / "data/external/bioval_v2/regulatory_activity/gencode.v50.annotation.gtf.gz", "rt") as f:
        for l in f:
            if l[0] == "#" or "\ttranscript\t" not in l or 'tag "MANE_Select"' not in l: continue
            p = l.split("\t"); a = p[8]
            if 'gene_type "protein_coding"' not in a: continue
            rows.append((re.search(r'gene_name "([^"]+)"', a).group(1), p[0], int(p[3]), int(p[4]), p[6]))
    g = pd.DataFrame(rows, columns=["gene", "chrom", "start", "end", "strand"]).drop_duplicates("gene")
    g["tss"] = np.where(g.strand == "+", g.start, g.end)
    return g


def window(g):
    return (g.tss - UP, g.tss + DOWN) if g.strand == "+" else (g.tss - DOWN, g.tss + UP)


def score(T, G):
    out = []
    for chrom, sub in T.groupby("chrom"):
        pos = sub.pos.to_numpy(); b = sub.mean_beta_train.to_numpy(); fa = sub[ACT].to_numpy(); fm = sub.frac_h3k27me3.to_numpy()
        for g in G[G.chrom == chrom].itertuples():
            lo, hi = window(g); i, j = np.searchsorted(pos, [lo, hi])
            if j - i < 30: continue
            p, bb, a, m = pos[i:j], b[i:j], fa[i:j], fm[i:j]; prom = np.abs(p - g.tss) <= 1000; far = np.abs(p - g.tss) > 2000
            if prom.sum() < 3: continue
            quiet = far & (a.max(1) < 0.05)
            ok = bb[prom].mean() < 0.2 and (a[prom].mean(0) > 0.2).all()
            fl = int((quiet & (bb > 0.7)).sum()); k27 = int((far & (m >= PEAK_T) & (a.max(1) < 0.05)).sum())
            out.append(dict(gene=g.gene, chrom=chrom, tss=g.tss, strand=g.strand, lo=lo, hi=hi, n_cpg=j - i, n_prom=int(prom.sum()), prom_beta=bb[prom].mean(),
                            n_quiet_meth=fl, n_k27me3_stretch=k27, ok=ok, score=ok * (min(fl, 40) / 40 + .5 * min(k27, 10) / 10 + .5 * min(j - i, 60) / 60)))
    return pd.DataFrame(out).sort_values("score", ascending=False)


def runs(sub, col):
    pos = sub.pos.to_numpy(); f = sub[col].to_numpy(); on = np.flatnonzero(f >= PEAK_T); res = []
    if len(on):
        for r in np.split(on, np.flatnonzero(np.diff(pos[on]) > GAP) + 1): res.append((col[5:], pos[r[0]], pos[r[-1]], f[r].mean()))
    return pd.DataFrame(res, columns=["mark", "start", "end", "frac"])


def export(T, G, c, od, tag):
    s = T[(T.chrom == c.chrom) & T.pos.between(c.lo, c.hi)]
    s.drop(columns="context").to_csv(od / f"{tag}_cpgs.csv", index=False)
    pd.concat([runs(s, "frac_" + m) for m in MARKS]).to_csv(od / f"{tag}_peaks.csv", index=False)
    ctx = s[s.context == "island"].pos.to_numpy(); A = []
    for r in (np.split(ctx, np.flatnonzero(np.diff(ctx) > 1000) + 1) if len(ctx) else []):  # CGI spans = runs of island-context array CpGs (approximate, array resolution)
        A.append(dict(kind="cgi_array_span", name="", chrom=c.chrom, start=r[0], end=r[-1], strand="", tss=np.nan))
    for g in G[(G.chrom == c.chrom) & (G.end >= c.lo) & (G.start <= c.hi)].itertuples():
        A.append(dict(kind="gene_MANE", name=g.gene, chrom=g.chrom, start=g.start, end=g.end, strand=g.strand, tss=g.tss))
    pd.DataFrame(A).to_csv(od / f"{tag}_annot.csv", index=False)
    act = (s[ACT].max(1) >= PEAK_T).to_numpy(); b = s.mean_beta_train.to_numpy()
    return dict(n=len(s), beta_in_active=round(b[act].mean(), 3), n_in=int(act.sum()), beta_outside=round(b[~act].mean(), 3), n_out=int((~act).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--genes", nargs=3); ap.add_argument("--top", type=int, default=20); a = ap.parse_args()
    od = S.ROOT / "outputs/paper_state_info_v1/fig1a_locus"; od.mkdir(parents=True, exist_ok=True)
    T, G = build_table(), mane_genes(); R = score(T, G)
    assert T.groupby("chrom").pos.apply(lambda x: x.is_monotonic_increasing).all() and R.score.max() > 0
    R.to_csv(od / "candidates_scored.csv", index=False); print(R.head(a.top).round(3).to_string(), flush=True)
    pick = R.set_index("gene").loc[list(a.genes)].reset_index() if a.genes else R.head(3)
    for k, c in enumerate(pick.itertuples(), 1):
        print(k, c.gene, f"{c.chrom}:{c.lo}-{c.hi}", export(T, G, c, od, f"cand{k}_{c.gene}"), flush=True)
