"""cup_tcga_epic: pan-cancer tumour-type classification. Train/val = TCGA 450K (>=150/class cap), test = pooled external EPIC cohorts.

  python -I prep_cup_tcga_epic.py build                 # external GEO series matrices -> data/processed/<ACC>/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}
  python -I prep_cup_tcga_epic.py run [arms,...] [tag]  # assemble arrays, call harness.run_all  (results in outputs/downstream_cls/cup_tcga_epic/<tag>)
TCGA labels: GDC API case->project (data/raw/cup_tcga_labels/cases.tsv, from api.gdc.cancer.gov/cases; TCGA h5 sample_name = case barcode).
Probe->GRCh38 crosswalk reused from data/processed/GSE42861/cpg_mapping.parquet (450K probes; EPIC-only probes are dropped = 450K∩EPIC).
"""
import gzip, json, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
sys.path.insert(0, str(ROOT / "scripts/downstream_cls"))

# acc -> (matrix file, label, function selecting samples from phenotype frame)
COHORTS = {
    "GSE121377": ("GSE121377_series_matrix.txt.gz", "TCGA-THCA", lambda p: p["tissue"].str.contains("tumor", case=False)),
    "GSE136380": ("GSE136380_series_matrix.txt.gz", "TCGA-LIHC", lambda p: p["tissue"].eq("HCC")),
    "GSE164269": ("GSE164269_series_matrix.txt.gz", "TCGA-MESO", lambda p: p["gsm"].notna()),
    "GSE230770": ("GSE230770_series_matrix.txt.gz", "TCGA-GBM", lambda p: p["gsm"].notna()),
    "GSE116298": ("GSE116298_series_matrix.txt.gz", "TCGA-GBM", lambda p: p["tissue"].str.contains("high-grade", case=False)),
    "GSE171994": ("GSE171994_series_matrix.txt.gz", "TCGA-HNSC", lambda p: p["gsm"].notna()),
    "GSE200707": ("GSE200707-GPL21145_series_matrix.txt.gz", "TCGA-ESCA", lambda p: p["tissue"].str.contains("tumour", case=False)),
    "GSE111336": ("GSE111336_series_matrix.txt.gz", "TCGA-PCPG", lambda p: p["sample type"].str.contains("tumor", case=False)),
}


def series_pheno(path):
    rows = {}
    with gzip.open(path, "rt") as f:
        for ln in f:
            if ln.startswith("!series_matrix_table_begin"): break
            v = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            if ln.startswith("!Sample_geo_accession"): rows["gsm"] = v
            elif ln.startswith("!Sample_title"): rows["title"] = v
            elif ln.startswith("!Sample_characteristics_ch1"):
                k = v[0].split(":")[0].strip()
                if k in rows: k = k + "_2"
                rows[k] = [x.split(":", 1)[1].strip() if ":" in x else x for x in v]
    return pd.DataFrame(rows)


def build(acc):
    fn, label, sel = COHORTS[acc]
    path = ROOT / "data/raw" / acc / fn
    ph = series_pheno(path); ph["keep"] = sel(ph).to_numpy()
    print(acc, "samples", len(ph), "kept", int(ph.keep.sum()), "->", label)
    cm = pd.read_parquet(ROOT / "data/processed/GSE42861/cpg_mapping.parquet")
    cm = cm[cm["output_column"].notna()].copy(); cm["output_column"] = cm["output_column"].astype(int)
    p2col = dict(zip(cm["probe_id"], cm["output_column"])); L = cm["output_column"].max() + 1
    df = pd.read_csv(path, sep="\t", comment="!", index_col=0, dtype={0: str})
    df.columns = [c.strip('"') for c in df.columns]; df.index = df.index.astype(str).str.strip('"')
    df = df[~df.index.duplicated()]
    df = df[df.index.isin(p2col)][ph.loc[ph.keep, "gsm"].tolist()]
    v = df.to_numpy(np.float32).T
    print("  probes mapped", df.shape[0], "range", np.nanmin(v), np.nanmax(v), "nan frac", float(np.isnan(v).mean()))
    assert np.nanmin(v) >= -1e-3 and np.nanmax(v) <= 1 + 1e-3, "not beta values"
    oc = np.array([p2col[p] for p in df.index])
    sums = np.zeros((v.shape[0], L), np.float32); cnt = np.zeros_like(sums)
    good = np.isfinite(v)
    np.add.at(sums.T, oc, np.where(good, v, 0).T); np.add.at(cnt.T, oc, good.T.astype(np.float32))
    with np.errstate(invalid="ignore"):
        beta = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan).astype(np.float32)
    u = cm.drop_duplicates("output_column").sort_values("output_column")
    out = ROOT / "data/processed" / acc; out.mkdir(parents=True, exist_ok=True)
    names = ph.loc[ph.keep, "gsm"].to_numpy(object)
    with h5py.File(out / "methylation.h5", "w") as o:
        o.create_dataset("beta", data=beta, chunks=(1, 8192), compression="gzip", compression_opts=1)
        o.create_dataset("cpg_idx", data=u["cpg_idx"].to_numpy(np.int64))
        o.create_dataset("chrom", data=u["chr"].to_numpy(object), dtype=h5py.string_dtype())
        o.create_dataset("pos", data=u["pos"].to_numpy(np.int64))
        o.create_dataset("sample_name", data=names, dtype=h5py.string_dtype())
        o.attrs.update({"source_accession": acc, "reference_build": "GRCh38", "coordinate_convention": "1-based position of CpG cytosine"})
    p = ph[ph.keep].copy(); p["label"] = label; p["sample_name"] = p["gsm"]
    p.drop(columns="keep").to_parquet(out / "phenotypes.parquet", index=False)
    cm.to_parquet(out / "cpg_mapping.parquet", index=False)


def assemble(cap=150, seed=0):
    from harness import chrpos_key
    gdc = pd.read_csv(ROOT / "data/raw/cup_tcga_labels/cases.tsv", sep="\t")
    case2proj = dict(zip(gdc.submitter_id, gdc["project.project_id"]))
    classes = sorted({v[1] for v in COHORTS.values()})
    # external
    ext = []
    for acc in COHORTS:
        with h5py.File(ROOT / f"data/processed/{acc}/methylation.h5") as f:
            b, k = f["beta"][:], f["cpg_idx"][:]
        lab = pd.read_parquet(ROOT / f"data/processed/{acc}/phenotypes.parquet")["label"].to_numpy()
        ext.append((acc, b, k, lab))
    ekeys = ext[0][2]
    assert all((e[2] == ekeys).all() for e in ext)
    present = np.all([np.isfinite(e[1]).mean(0) > 0.9 for e in ext], axis=0)   # probe on every external cohort's matrix
    # TCGA
    f = h5py.File(ROOT / "data/methylation/tcga_array_official_full.h5")
    names = f["sample_name"][:].astype(str); proj = pd.Series(names).map(case2proj).to_numpy()
    reg = pd.read_parquet(ROOT / "data/cpg/registries/array_cpg_map.parquet", columns=["cpg_idx", "chr", "pos"]).set_index("cpg_idx")
    tk = chrpos_key(reg.loc[f["cpg_idx"][:], "chr"].to_numpy(), reg.loc[f["cpg_idx"][:], "pos"].to_numpy())
    rng = np.random.default_rng(seed); tr_i, va_i = [], []
    for c in classes:
        idx = np.where(proj == c)[0]; idx = rng.permutation(idx)[:cap]
        nv = max(int(round(0.2 * len(idx))), 1); va_i += list(idx[:nv]); tr_i += list(idx[nv:])
    tr_i, va_i = np.sort(tr_i), np.sort(va_i)
    common = np.intersect1d(tk, ekeys[present])
    ti = pd.Series(np.arange(len(tk)), index=tk)[common].to_numpy(); ei = pd.Series(np.arange(len(ekeys)), index=ekeys)[common].to_numpy()
    o = np.argsort(ti); ti, ei, common = ti[o], ei[o], common[o]
    rd = lambda ix: f["beta"][ix][:, ti].astype(np.float32)
    Xtr, Xva = rd(tr_i), rd(va_i)
    cid = {c: i for i, c in enumerate(classes)}
    ytr, yva = (np.array([cid[p] for p in proj[i]]) for i in (tr_i, va_i))
    Xte = np.concatenate([e[1][:, ei] for e in ext]); yte = np.array([cid[l] for e in ext for l in e[3]])
    srcs = np.concatenate([[e[0]] * len(e[3]) for e in ext])
    meta = {"classes": classes, "tcga_cap_per_class": cap, "n_cpg_common": int(len(common)), "test_cohorts": {e[0]: [int(len(e[3])), e[3][0]] for e in ext},
            "train_per_class": np.bincount(ytr, minlength=len(classes)).tolist(), "val_per_class": np.bincount(yva, minlength=len(classes)).tolist(),
            "test_per_class": np.bincount(yte, minlength=len(classes)).tolist()}
    print(json.dumps(meta, indent=1))
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte, keys=common, meta=meta)


def run(arms, tag, K=20000):
    from harness import run_all
    data = assemble()
    out = ROOT / "outputs/downstream_cls/cup_tcga_epic" / tag
    (ROOT / "outputs/downstream_cls/cup_tcga_epic").mkdir(parents=True, exist_ok=True)
    run_all(data, out, seed=0, K=K, select="var", n_trials=6, arms=tuple(arms))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for a in (sys.argv[2:] or COHORTS): build(a)
    else:
        run(sys.argv[2].split(","), sys.argv[3] if len(sys.argv) > 3 else "K20000_beta", int(sys.argv[4]) if len(sys.argv) > 4 else 20000)
