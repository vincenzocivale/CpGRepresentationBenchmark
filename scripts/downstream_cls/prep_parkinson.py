"""Prepare GSE111629 (PEG, 572) and GSE145361 (SGPD, 1974) -> data/processed/<ACC>/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}.

Both are 450K (GPL13534); probe->GRCh38 crosswalk is reused from data/processed/GSE42861/cpg_mapping.parquet (same array,
built from illumina_metadata.db, +1 to 1-based cytosine). Duplicate-coordinate probes -> nanmean. Untrusted downloads: read by this
script only (run with python -I). Usage: python -I prep_parkinson.py GSE111629|GSE145361
"""
import gzip, io, json, re, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark")
BETA = {"GSE111629": "GSE111629_PEGblood_450kMethylationDataBackgroundNormalized.txt.gz",
        "GSE145361": "GSE145361_Vallerga2020_NCOMMS_AvgBeta_Matrix-file.txt.gz"}


def series_pheno(acc):
    rows = {}
    with gzip.open(ROOT / f"data/raw/{acc}/{acc}_series_matrix.txt.gz", "rt") as f:
        for ln in f:
            if ln.startswith("!Sample_geo_accession"): rows["gsm"] = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            elif ln.startswith("!Sample_title"): rows["title"] = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            elif ln.startswith("!Sample_source_name_ch1"): rows["source"] = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                v = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
                k = v[0].split(":")[0].strip()
                rows[k] = [x.split(":", 1)[1].strip() if ":" in x else x for x in v]
    return pd.DataFrame(rows)


def main(acc):
    ph = series_pheno(acc)
    if acc == "GSE111629":
        ph["col"] = ph["source"]  # X3999979001_R01C01
        ph["disease_label"] = ph["disease state"].str.contains("Parkinson").astype(int)
        ph["age"] = pd.to_numeric(ph["age"], errors="coerce"); ph["sex"] = ph["gender"].str[0]
    else:
        ph["col"] = ph["title"]
        ph["disease_label"] = ph["disease-state"].str.contains("Parkinson").astype(int)
        ph["age"] = np.nan; ph["sex"] = ph["gender"].str[0]
    ph["chip"] = ph["col"].str.replace("^X", "", regex=True).str.split("_").str[0]
    print(acc, "series matrix:", len(ph), ph["disease_label"].value_counts().to_dict())

    cm = pd.read_parquet(ROOT / "data/processed/GSE42861/cpg_mapping.parquet")
    cm = cm[cm["output_column"].notna()].copy(); cm["output_column"] = cm["output_column"].astype(int)
    p2col = dict(zip(cm["probe_id"], cm["output_column"]))
    L = cm["output_column"].max() + 1

    path = ROOT / "data/raw" / acc / BETA[acc]
    with gzip.open(path, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
    cols = header[1:]
    print("beta file samples:", len(cols))
    ph = ph.set_index("col")
    missing = [c for c in cols if c not in ph.index]
    print("beta cols without phenotype:", len(missing), "| phenotype rows w/o beta:", len(set(ph.index) - set(cols)))
    keep = [i for i, c in enumerate(cols) if c in ph.index]
    names = [cols[i] for i in keep]
    n = len(names)
    sums = np.zeros((n, L), np.float32); cnt = np.zeros((n, L), np.float32)
    with pd.read_csv(path, sep="\t", chunksize=20000, index_col=0, usecols=[0] + [i + 1 for i in keep], dtype={0: str}) as rd:
        for ch in rd:
            ch = ch[~ch.index.duplicated()]
            ok = ch.index.isin(p2col)
            ch = ch[ok]; oc = np.array([p2col[p] for p in ch.index])
            v = ch.to_numpy(np.float32).T  # n x chunk
            good = np.isfinite(v)
            np.add.at(sums.T, oc, np.where(good, v, 0).T); np.add.at(cnt.T, oc, good.T.astype(np.float32))
    with np.errstate(invalid="ignore"):
        beta = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan).astype(np.float32)
    print("beta range", np.nanmin(beta), np.nanmax(beta), "missing frac", float(np.isnan(beta).mean()))
    miss_cols = np.isnan(beta).all(0)
    print("loci with no data:", int(miss_cols.sum()))
    u = cm.drop_duplicates("output_column").sort_values("output_column")
    out = ROOT / "data/processed" / acc; out.mkdir(parents=True, exist_ok=True)
    with h5py.File(out / "methylation.h5", "w") as o:
        o.create_dataset("beta", data=beta, chunks=(1, 8192), compression="gzip", compression_opts=1)
        o.create_dataset("cpg_idx", data=u["cpg_idx"].to_numpy(np.int64))
        o.create_dataset("chrom", data=u["chr"].to_numpy(object), dtype=h5py.string_dtype())
        o.create_dataset("pos", data=u["pos"].to_numpy(np.int64))
        o.create_dataset("sample_name", data=np.array(names, dtype=object), dtype=h5py.string_dtype())
        o.attrs.update({"source_accession": acc, "reference_build": "GRCh38", "coordinate_convention": "1-based position of CpG cytosine"})
    p = ph.loc[names].reset_index().rename(columns={"col": "sample_name"})
    p[["sample_name", "gsm", "sex", "age", "chip", "disease_label"]].to_parquet(out / "phenotypes.parquet", index=False)
    cm.to_parquet(out / "cpg_mapping.parquet", index=False)
    (out / "qc.json").write_text(json.dumps({"n": n, "classes": p["disease_label"].value_counts().to_dict(), "L": int(L)}))


if __name__ == "__main__":
    main(sys.argv[1])
