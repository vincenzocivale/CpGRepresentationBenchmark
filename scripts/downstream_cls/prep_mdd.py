"""MDD vs control (blood), leave-one-cohort-out. Builds data/processed/mdd/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}
from three GEO cohorts with verified binary MDD/control labels and betas, then calls harness.run_all.

Cohorts used (see outputs/downstream_cls/mdd/REPORT.md for the verification of the candidate list):
  MPIP  = GSE125105  450K, whole blood, case=489 / control=210  (supplementary matrix_normalized, betas + detP)
  DHRC  = GSE198904  EPIC (cohort 2 only: MDD vs HC; cohort 1 OBSERVE-MDD has no controls), repeated samples per subject
  DEX   = GSE74414   450K, MDD 'disease state' vs control, BASELINE samples only (dexamethasone-stimulated ones excluded)
Excluded: GSE72680 (no MDD diagnosis, only 'treatment for depression'), GSE113725 (case/control status not in GEO metadata).
Probe set = probes present in all used cohorts AND in the repo's 450K->GRCh38 crosswalk (GSE147221 cpg_mapping, mapped_unique cg probes)
=> 450K ∩ EPIC.  Betas with detection P > 0.01 (where provided) -> NaN.

usage: prep_mdd.py build            # make processed triple (slow, one-off)
       prep_mdd.py run --test MPIP --arms beta_lr beta_mlp [--tag x] [--K 20000]
"""
import argparse, gzip, json, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed/mdd"
OUT = ROOT / "outputs/downstream_cls/mdd"
MAPSRC = ROOT / "data/processed/GSE147221/cpg_mapping.parquet"


def series_meta(acc, fname=None):
    p = RAW / acc / (fname or f"{acc}_series_matrix.txt.gz")
    d = {}
    for l in gzip.open(p, "rt", errors="ignore"):
        if l.startswith("!Sample_") and l.split("\t")[0] in ("!Sample_title", "!Sample_geo_accession", "!Sample_characteristics_ch1"):
            r = [x.strip('"') for x in l.rstrip("\n").split("\t")[1:]]
            k = l.split("\t")[0]
            if k == "!Sample_characteristics_ch1":
                k = r[0].split(":")[0].strip().lower()
                r = [x.split(":", 1)[1].strip() if ":" in x else x for x in r]
            d[k] = r
        if l.startswith('"ID_REF"') or l.startswith("!series_matrix_table_begin"):
            break
    return pd.DataFrame(d)


def read_betas(path, probes, beta_cols, det_cols=None, chunk=25000, sep="\t"):
    """stream a probes x samples text matrix. beta_cols/det_cols: positional column indices (after the probe-id index)."""
    pset = set(probes)
    ids, blocks = [], []
    for ch in pd.read_csv(path, sep=sep, index_col=0, chunksize=chunk, low_memory=False):
        ch = ch[ch.index.isin(pset)]
        B = ch.iloc[:, beta_cols].to_numpy(np.float32)
        if det_cols is not None:
            B[ch.iloc[:, det_cols].to_numpy(np.float32) > 0.01] = np.nan
        ids += list(ch.index); blocks.append(B)
    return np.array(ids), np.concatenate(blocks).T  # samples x probes


def header(path, sep="\t"):
    return pd.read_csv(path, sep=sep, nrows=0).columns.tolist()


def build():
    PROC.mkdir(parents=True, exist_ok=True)
    cmap = pd.read_parquet(MAPSRC)
    cmap = cmap[(cmap.mapping_status == "mapped_unique") & cmap.probe_id.str.startswith("cg")].drop_duplicates("cpg_idx")
    probes = set(cmap.probe_id)
    parts = {}
    # ---- MPIP
    m = series_meta("GSE125105"); m["col"] = m["!Sample_title"].str.replace("genomic DNA from ", "", regex=False)
    f = RAW / "GSE125105/GSE125105_matrix_normalized.txt.gz"; h = header(f)  # h[0]=ID_REF, then sample, sample_Det...
    bidx = [i for i, c in enumerate(h[1:]) if not c.endswith("_DetectionPval")]
    didx = [i for i, c in enumerate(h[1:]) if c.endswith("_DetectionPval")]
    assert [h[1:][i] for i in bidx] == [h[1:][i].replace("_DetectionPval", "") for i in didx]
    # pandas: header has 1+2N names, rows 2+2N fields -> first field is row index, ID_REF column holds probe id
    def rd_mpip():
        pset, ids, bl = probes, [], []
        for ch in pd.read_csv(f, sep="\t", chunksize=25000, low_memory=False, index_col=0):
            ch = ch[ch["ID_REF"].isin(pset)]
            B = ch.iloc[:, [i + 1 for i in bidx]].to_numpy(np.float32)
            B[ch.iloc[:, [i + 1 for i in didx]].to_numpy(np.float32) > 0.01] = np.nan
            ids += list(ch["ID_REF"]); bl.append(B)
        return np.array(ids), np.concatenate(bl).T
    ids, B = rd_mpip(); names = [h[1:][i] for i in bidx]
    pos = {n: i for i, n in enumerate(names)}
    m = m[m.col.isin(pos)].reset_index(drop=True)
    B = B[[pos[c] for c in m.col]]
    ph = pd.DataFrame({"sample": m["!Sample_geo_accession"], "cohort": "MPIP", "subject": "MPIP_" + m["!Sample_geo_accession"],
                       "label": (m["diagnosis"] == "case").astype(int), "age": pd.to_numeric(m["age"], errors="coerce"), "sex": m["sex"], "platform": "450K"})
    parts["MPIP"] = (ids, B, ph); print("MPIP", B.shape, flush=True)
    # ---- DEX (GSE74414)
    m = series_meta("GSE74414")
    f = RAW / "GSE74414/GSE74414_all_beta_values.txt.gz"; h = header(f)[1:]
    keep = m[(m["treatment"] == "baseline")].copy()
    keep = keep[keep["!Sample_geo_accession"].isin(h)]
    ids, B = read_betas(f, probes, [h.index(g) for g in keep["!Sample_geo_accession"]])
    ph = pd.DataFrame({"sample": keep["!Sample_geo_accession"].values, "cohort": "DEX", "subject": "DEX_" + keep["subject"].values,
                       "label": (keep["disease state"] == "major depressive disorder").astype(int).values,
                       "age": pd.to_numeric(keep["age"], errors="coerce").values, "sex": keep["gender"].values, "platform": "450K"})
    parts["DEX"] = (ids, B, ph); print("DEX", B.shape, flush=True)
    # ---- DHRC (GSE198904 cohort 2)
    m = series_meta("GSE198904"); m = m[(m["cohort"] == "Cohort 2") & m["diagnosis"].isin(["MDD", "HC"])]
    f = RAW / "GSE198904/GSE198904_DHRC_Matrix_processed.txt.gz"; h = header(f)  # 2N names (beta,det interleaved), rows 2N+1 fields
    sid = [c.split(".")[0] for c in h]
    assert all(sid[i] == sid[i + 1] for i in range(0, len(sid), 2))
    first = {sid[i]: i // 2 for i in range(0, len(sid), 2)}
    m = m[m["!Sample_title"].isin(first)].reset_index(drop=True)
    bi = [2 * first[t] for t in m["!Sample_title"]]
    ids, B = read_betas(f, probes, bi, [i + 1 for i in bi])
    ph = pd.DataFrame({"sample": m["!Sample_geo_accession"], "cohort": "DHRC", "subject": "DHRC_" + m["subject"],
                       "label": (m["diagnosis"] == "MDD").astype(int), "age": pd.to_numeric(m["age"], errors="coerce"), "sex": m["gender"], "platform": "EPIC"})
    parts["DHRC"] = (ids, B, ph); print("DHRC", B.shape, flush=True)
    # ---- common probes, in a fixed order
    common = sorted(set.intersection(*[set(p[0]) for p in parts.values()]))
    X, P = [], []
    for k, (ids, B, ph) in parts.items():
        ix = pd.Series(np.arange(len(ids)), index=ids)[common].to_numpy()
        X.append(B[:, ix]); P.append(ph)
    X, ph = np.concatenate(X), pd.concat(P, ignore_index=True)
    cm = cmap.set_index("probe_id").loc[common].reset_index()
    cm["output_column"] = np.arange(len(cm))
    with h5py.File(PROC / "methylation.h5", "w") as f:
        f.create_dataset("beta", data=X, compression="gzip", chunks=(64, 4096))
        f.create_dataset("cpg_idx", data=cm.cpg_idx.to_numpy(np.int64))
        f.create_dataset("chrom", data=cm.chr.to_numpy().astype("S"))
        f.create_dataset("pos", data=cm.pos.to_numpy(np.int64))
        f.create_dataset("sample_name", data=ph["sample"].to_numpy().astype("S"))
    ph.to_parquet(PROC / "phenotypes.parquet"); cm.to_parquet(PROC / "cpg_mapping.parquet")
    qc = {"n": len(ph), "L": len(cm), "by_cohort": ph.groupby("cohort").label.agg(["size", "sum"]).to_dict(), "nan_frac": float(np.isnan(X).mean())}
    (PROC / "qc.json").write_text(json.dumps(qc, indent=1)); print(qc)


def val_split(ph_tr, seed=0, frac=0.2):
    """stratified (cohort x label) split of TRAIN cohorts at subject level (subjects never straddle)."""
    rng = np.random.default_rng(seed)
    sub = ph_tr.groupby("subject").agg(cohort=("cohort", "first"), label=("label", "max")).reset_index()
    val = []
    for _, g in sub.groupby(["cohort", "label"]):
        s = g.subject.to_numpy(); rng.shuffle(s); val += list(s[: max(1, int(round(frac * len(s))))])
    return ph_tr.subject.isin(val).to_numpy()


def run(a):
    from scripts.downstream_cls.harness import run_all
    ph = pd.read_parquet(PROC / "phenotypes.parquet")
    with h5py.File(PROC / "methylation.h5") as f:
        keys, X = f["cpg_idx"][:], f["beta"][:]
        chrom, pos = f["chrom"][:].astype(str), f["pos"][:]
    from scripts.downstream_cls.harness import chrpos_key
    keys = chrpos_key(chrom, pos)
    te = (ph.cohort == a.test).to_numpy(); tr_ix = np.where(~te)[0]
    isval = val_split(ph.iloc[tr_ix].reset_index(drop=True), seed=0)
    va_ix, tr_ix = tr_ix[isval], tr_ix[~isval]; te_ix = np.where(te)[0]
    y = ph.label.to_numpy()
    assert not set(ph.subject.iloc[tr_ix]) & set(ph.subject.iloc[va_ix])
    data = dict(Xtr=X[tr_ix], ytr=y[tr_ix], Xva=X[va_ix], yva=y[va_ix], Xte=X[te_ix], yte=y[te_ix], keys=keys,
                meta=dict(test_cohort=a.test, train_cohorts=sorted(set(ph.cohort[~te])), n_pos={"tr": int(y[tr_ix].sum()), "va": int(y[va_ix].sum()), "te": int(y[te_ix].sum())}))
    out = OUT / f"test_{a.test}_{a.tag}"
    print({k: v.shape for k, v in data.items() if hasattr(v, "shape")}, data["meta"], flush=True)
    run_all(data, out, seed=a.seed, K=a.K, arms=tuple(a.arms))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd")
    sp.add_parser("build")
    r = sp.add_parser("run"); r.add_argument("--test", default="MPIP"); r.add_argument("--arms", nargs="+", default=["beta_lr", "beta_mlp"])
    r.add_argument("--tag", default="K20000"); r.add_argument("--K", type=int, default=20000); r.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build() if a.cmd == "build" else run(a)
