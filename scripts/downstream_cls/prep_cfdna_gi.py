"""cfdna_gi: EpiPanGI Dx (GSE149438, 300 cfDNA targeted-BS samples; hg19) as TEST; public GI tissue 450K (tumour vs normal) as TRAIN.

Stages (rerunnable, cached):
  python -I prep_cfdna_gi.py cfdna    # tar -> data/processed/GSE149438/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}  (GRCh38 via pyliftover)
  python -I prep_cfdna_gi.py tissue   # GEO 450K series matrices -> data/processed/GSE149438/tissue_train.npz (restricted to panel-universe CpGs)
  python prep_cfdna_gi.py run [arms...] [--K 20000] [--tag x]   # harness run_all; results in outputs/downstream_cls/cfdna_gi/
Downloaded files are untrusted -> stages cfdna/tissue should be run with `python -I`.
"""
import gzip, io, json, re, sys, tarfile
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed/GSE149438"
OUT = ROOT / "outputs/downstream_cls/cfdna_gi"
MIN_DEPTH = 10          # per-CpG per-sample read depth for a beta to be called
MIN_FRAC = 0.5          # CpG kept in the panel universe if called in >= this fraction of cfDNA samples
CH = {str(i): i for i in range(1, 23)} | {"X": 23, "Y": 24}
TISSUE = {  # accession -> (label rule on source/char text, group col)
    "GSE48684": "CRC", "GSE72872": "EAC", "GSE49149": "PDAC", "GSE54503": "HCC"}


def series_pheno(path):
    rows, chars = {}, []
    with gzip.open(path, "rt") as f:
        for ln in f:
            if ln.startswith("!series_matrix_table_begin"): break
            t = ln.rstrip("\n").split("\t")
            v = [x.strip('"') for x in t[1:]]
            if ln.startswith("!Sample_geo_accession"): rows["gsm"] = v
            elif ln.startswith("!Sample_title"): rows["title"] = v
            elif ln.startswith("!Sample_source_name_ch1"): rows["source"] = v
            elif ln.startswith("!Sample_characteristics_ch1"): chars.append(v)
    for v in chars:
        k = v[0].split(":")[0].strip(); k = k if k not in rows else k + "_2"
        rows[k] = [x.split(":", 1)[1].strip() if ":" in x else x for x in v]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- cfDNA
def stage_cfdna():
    ph = series_pheno(RAW / "GSE149438/GSE149438_series_matrix.txt.gz")
    ph["fname"] = ph["gsm"]  # matched by GSM prefix in tar member name
    tf = tarfile.open(RAW / "GSE149438/GSE149438_RAW.tar")
    members = {m.name.split("_")[0]: m for m in tf.getmembers() if m.isfile()}
    assert set(ph["gsm"]) <= set(members), "missing sample files"
    # pass 1: store per-sample (key_hg19, C, CT) for rows with depth >= MIN_DEPTH
    keys, Cs, Ts = [], [], []
    for i, g in enumerate(ph["gsm"]):
        d = pd.read_csv(io.BytesIO(gzip.decompress(tf.extractfile(members[g]).read())), sep="\t", usecols=["chr", "pos", "strand", "context", "C_count", "CT_count"])
        d = d[(d.context == "CG") & (d.strand == "+") & (d.CT_count >= MIN_DEPTH)]
        d = d[d.chr.str.replace("chr", "").isin(CH)]
        c = d.chr.str.replace("chr", "").map(CH).to_numpy(np.int64)
        keys.append(c * 10**9 + d.pos.to_numpy(np.int64)); Cs.append(d.C_count.to_numpy(np.float32)); Ts.append(d.CT_count.to_numpy(np.float32))
        if i % 25 == 0: print("read", i, len(d), flush=True)
    allk, cnt = np.unique(np.concatenate(keys), return_counts=True)
    keep = allk[cnt >= MIN_FRAC * len(ph)]
    print(f"hg19 CpGs called (depth>={MIN_DEPTH}) in >= {MIN_FRAC:.0%} samples: {len(keep)} (union {len(allk)})")
    B = np.full((len(ph), len(keep)), np.nan, np.float32)
    for i, (k, c, t) in enumerate(zip(keys, Cs, Ts)):
        j = np.searchsorted(keep, k); j = np.clip(j, 0, len(keep) - 1); ok = keep[j] == k
        B[i, j[ok]] = c[ok] / t[ok]
    # liftover hg19 -> GRCh38 (C position, 1-based; pyliftover is 0-based)
    from pyliftover import LiftOver
    lo = LiftOver("hg19", "hg38")
    inv = {v: k for k, v in CH.items()}
    new, chrom, pos, valid = np.zeros(len(keep), np.int64), [], np.zeros(len(keep), np.int64), np.zeros(len(keep), bool)
    for n, k in enumerate(keep):
        c, p = int(k // 10**9), int(k % 10**9)
        r = lo.convert_coordinate(f"chr{inv[c]}", p - 1)
        if r and len(r) == 1 and r[0][0] == f"chr{inv[c]}":
            valid[n] = True; pos[n] = r[0][1] + 1; new[n] = c * 10**9 + pos[n]
    chrom = np.array([f"chr{inv[int(k // 10**9)]}" for k in keep], dtype=object)
    print("lifted uniquely & same chrom:", valid.sum(), "/", len(keep))
    # check build: how many panel CpGs coincide with a 450K GRCh38 probe, lifted vs unlifted
    cm = pd.read_parquet(ROOT / "data/processed/GSE42861/cpg_mapping.parquet")
    probe_keys = set(cm.cpg_idx.to_numpy())
    print("overlap with 450K probe keys: lifted", int(np.isin(new[valid], list(probe_keys)).sum()), "| NOT lifted (hg19 coords as is)", int(np.isin(keep, list(probe_keys)).sum()))
    B, keep19, new, chrom, pos = B[:, valid], keep[valid], new[valid], chrom[valid], pos[valid]
    o = np.argsort(new); u = ~pd.Series(new[o]).duplicated().to_numpy()
    sel = o[u]
    PROC.mkdir(parents=True, exist_ok=True)
    with h5py.File(PROC / "methylation.h5", "w") as f:
        f.create_dataset("beta", data=B[:, sel], chunks=(1, 8192), compression="gzip", compression_opts=1)
        f.create_dataset("cpg_idx", data=new[sel]); f.create_dataset("chrom", data=chrom[sel], dtype=h5py.string_dtype()); f.create_dataset("pos", data=pos[sel])
        f.create_dataset("sample_name", data=ph["title"].to_numpy(object), dtype=h5py.string_dtype())
        f.attrs.update({"source_accession": "GSE149438", "reference_build": "GRCh38 (lifted from hg19 with pyliftover)", "coordinate_convention": "1-based CpG cytosine", "min_depth": MIN_DEPTH})
    pd.DataFrame({"cpg_idx": new[sel], "chr": chrom[sel], "pos": pos[sel], "hg19_key": keep19[sel]}).to_parquet(PROC / "cpg_mapping.parquet", index=False)
    ph["label_group"] = ph["source"]
    ph["disease_label"] = (ph["source"] != "Normal").astype(int)
    ph["age"] = pd.to_numeric(ph["age"], errors="coerce")
    ph.rename(columns={"title": "sample_name"})[["sample_name", "gsm", "label_group", "disease_label", "age", "Stage"]].to_parquet(PROC / "phenotypes.parquet", index=False)
    print(ph["source"].value_counts().to_dict())


# ---------------------------------------------------------------- tissue 450K
def read_probe_matrix(path, probe2col_set, beta_file=False):
    """returns (probe_ids, array n_probe x n_samples, sample_ids) restricted to probes in the given set."""
    ids, blocks = [], []
    op = gzip.open(path, "rt")
    if not beta_file:
        for ln in op:
            if ln.startswith("!series_matrix_table_begin"): break
    rd = pd.read_csv(op, sep="\t", chunksize=50000, index_col=0, comment="!" if beta_file else None, low_memory=False)
    cols = None
    for ch in rd:
        if cols is None: cols = [c.strip('"') for c in ch.columns]
        ch.index = ch.index.astype(str).str.strip('"')
        ch = ch[ch.index.isin(probe2col_set)]
        ids += list(ch.index); blocks.append(ch.apply(pd.to_numeric, errors="coerce").to_numpy(np.float32))
    return ids, np.concatenate(blocks), cols


def tissue_labels(acc, ph):
    """-> DataFrame(gsm, y, group, study) with y=1 tumour / 0 normal; adenoma, Barrett's, IM etc. dropped."""
    s = ph["source"].str.lower()
    if acc == "GSE48684":
        ds = ph["disease status"]
        y = np.where(ds == "cancer", 1, np.where(ds.str.startswith("normal"), 0, -1))
        num = ph["title"].str.extract(r"CRC patients? (\d+)")[0]  # tumour + matched normal of the same CRC patient share a group
        grp = np.where(num.notna(), "crc" + num.fillna(""), ph["title"])
    elif acc == "GSE72872":
        t = ph["tissue"].str.lower()
        y = np.where(t == "tumour", 1, np.where(t.isin(["normal", "stomach"]), 0, -1))  # Barrett's (and anything else) dropped
        grp = ph["title"].str.split().str[0]
    elif acc == "GSE49149":
        y = np.where(s == "tumor", 1, np.where(s == "adjacent", 0, -1)); grp = ph["title"]
    elif acc == "GSE54503":
        y = np.where(s.str.contains("hcc tumor"), 1, np.where(s.str.contains("adjacent"), 0, -1)); grp = ph["title"]
    return pd.DataFrame({"gsm": ph["gsm"], "y": y, "group": grp, "title": ph["title"], "src": ph["source"], "study": acc})


def stage_tissue():
    cm = pd.read_parquet(ROOT / "data/processed/GSE42861/cpg_mapping.parquet")
    cm = cm[cm.mapping_status == "mapped_unique"].drop_duplicates("cpg_idx")
    with h5py.File(PROC / "methylation.h5") as f: panel = f["cpg_idx"][:]
    cm = cm[cm.cpg_idx.isin(panel)].sort_values("cpg_idx")
    print("panel CpGs", len(panel), "that are 450K probes:", len(cm))
    p2k = dict(zip(cm.probe_id, cm.cpg_idx)); keys = cm.cpg_idx.to_numpy(); kpos = {k: i for i, k in enumerate(keys)}
    Xs, meta = [], []
    for acc in TISSUE:
        ph = series_pheno(RAW / acc / f"{acc}_series_matrix.txt.gz")
        lab = tissue_labels(acc, ph)
        print(acc, "n =", len(ph), "| tumour/normal/dropped:", {k: int((lab.y == k).sum()) for k in (1, 0, -1)}, flush=True)
        ids, A, cols = read_probe_matrix(RAW / acc / f"{acc}_series_matrix.txt.gz", set(p2k))
        assert [c for c in cols] == list(ph["gsm"]), "column/GSM order mismatch"
        X = np.full((len(ph), len(keys)), np.nan, np.float32)
        cidx = np.array([kpos[p2k[p]] for p in ids]); X[:, cidx] = A.T
        print("   beta range", np.nanmin(X), np.nanmax(X), "probes found", len(ids), "NaN frac", float(np.isnan(X).mean()))
        m = lab.y.to_numpy() >= 0
        Xs.append(X[m]); meta.append(lab[m])
    X = np.concatenate(Xs); meta = pd.concat(meta, ignore_index=True)
    np.savez_compressed(PROC / "tissue_train.npz", X=X, keys=keys)
    meta.to_parquet(PROC / "tissue_meta.parquet", index=False)
    print(meta.groupby(["study", "y"]).size())


# ---------------------------------------------------------------- run harness
def stage_run(arms, K, tag, seed=0):
    sys.path.insert(0, str(ROOT / "scripts/downstream_cls"))
    import harness
    z = np.load(PROC / "tissue_train.npz"); X, keys = z["X"], z["keys"]
    meta = pd.read_parquet(PROC / "tissue_meta.parquet"); y = meta.y.to_numpy()
    with h5py.File(PROC / "methylation.h5") as f:
        pk = f["cpg_idx"][:]; Xte = f["beta"][:][:, np.searchsorted(pk, keys)].astype(np.float32); assert (pk[np.searchsorted(pk, keys)] == keys).all()
    ph = pd.read_parquet(PROC / "phenotypes.parquet"); yte = ph.disease_label.to_numpy()
    # validation = stratified (study x label) GROUP-wise 20% of the tissue set (tumour/adjacent pairs of one patient stay together)
    rng = np.random.default_rng(0); va = np.zeros(len(y), bool)
    for st, d in meta.groupby("study"):
        g = np.array(sorted(set(d.group))); rng.shuffle(g); vg = set(g[: max(1, int(round(0.2 * len(g))))]); va[d.index[d.group.isin(vg)]] = True
    print("val:", {st: (int(va[meta.study == st].sum()), int((meta.study == st).sum())) for st in meta.study.unique()}, "val y:", np.bincount(y[va]), "train y:", np.bincount(y[~va]))
    data = dict(Xtr=X[~va], ytr=y[~va], Xva=X[va], yva=y[va], Xte=Xte, yte=yte, keys=keys,
                meta=dict(dataset="cfdna_gi", train="GEO GI tissue 450K (GSE48684 CRC, GSE72872 EAC, GSE49149 PDAC, GSE54503 HCC) tumour vs normal",
                          test="GSE149438 cfDNA panel", min_depth=MIN_DEPTH, tag=tag))
    out = OUT / (tag or "main")
    return harness.run_all(data, out, seed=seed, K=K, arms=tuple(arms) if arms else ("beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "cfdna": stage_cfdna()
    elif st == "tissue": stage_tissue()
    else:
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("st"); ap.add_argument("arms", nargs="*"); ap.add_argument("--K", type=int, default=20000); ap.add_argument("--tag", default="main")
        a = ap.parse_args(); stage_run(a.arms, a.K, a.tag)
