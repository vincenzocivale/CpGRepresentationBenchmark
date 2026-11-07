#!/usr/bin/env python
"""GSE140686 sarcoma methylation-class benchmark (Protocol A: train/val = 450K reference samples, test = EPIC reference samples).

stage `build`: raw GEO files -> data/processed/GSE140686/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}
stage `run`  : splits + harness.run_all (arms via --arms), results in outputs/downstream_cls/sarcoma_GSE140686/<tag>/
Labels: Koelsche 2021 Nat Commun Supplementary Data 2 (MOESM4 xlsx -> paper/reference_labels.csv via base python pandas; env lacks openpyxl); GEO has no labels.
Validation-set (428 EPIC) has NO ground-truth methylation class in the paper (only classifier calls) -> unused.
"""
import argparse, gzip, json, pickle, re, sqlite3, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/downstream_cls")); sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data/raw/GSE140686"; PROC = ROOT / "data/processed/GSE140686"
OUT = ROOT / "outputs/downstream_cls/sarcoma_GSE140686"
DB = "/data2/home/vcivale/projects/methylation/methylation-fm-benchmark/data/cpgpt/dna_dependencies/illumina_metadata.db"
PLATS = {"450K": "GPL13534", "EPIC": "GPL21145"}


def series_meta(plat):
    d = {}
    for l in gzip.open(RAW / f"GSE140686-{PLATS[plat]}_series_matrix.txt.gz", "rt"):
        if l.startswith("!Sample_geo_accession"): d["gsm"] = [x.strip('"\n') for x in l.split("\t")[1:]]
        elif l.startswith("!Sample_description") and "desc" in d: d["name"] = [x.strip('"\n') for x in l.split("\t")[1:]]
        elif l.startswith("!Sample_description"): d["desc"] = 1
        elif l.startswith("!Sample_characteristics_ch1") and "material" in l: d["prep"] = [x.strip('"\n').split(": ")[1] for x in l.split("\t")[1:]]
        elif l.startswith("!Sample_supplementary_file") and "idat" not in d: d["idat"] = [re.search(r"_(\d+_R\d+C\d+)_", x).group(1) for x in l.split("\t")[1:]]
    d.pop("desc"); return pd.DataFrame(d).assign(platform=plat)


def read_matrix(plat, pthr=0.01):
    p = RAW / f"GSE140686_{PLATS[plat]}_matrix_processed.txt.gz"
    hdr = pd.read_csv(p, sep="\t", nrows=0).columns.tolist()
    import pyarrow as pa, pyarrow.csv as pc
    names = [hdr[i] for i in range(1, len(hdr), 2)]; probes, blocks = [], []
    cn = [f"c{i}" for i in range(len(hdr))]
    rd = pc.open_csv(p, read_options=pc.ReadOptions(column_names=cn, skip_rows=1, block_size=1 << 27, use_threads=True),
                     parse_options=pc.ParseOptions(delimiter="\t"),
                     convert_options=pc.ConvertOptions(column_types={c: pa.float32() for c in cn[1:]} | {"c0": pa.string()}))
    for rb in rd:   # columns interleave beta, Detection Pval
        ids = rb.column(0).to_numpy(zero_copy_only=False)
        M = np.stack([c.to_numpy(zero_copy_only=False) for c in rb.columns[1:]], 1).astype(np.float32)
        probes.append(ids); blocks.append((M[:, 0::2], M[:, 1::2]))
        print(plat, sum(len(x) for x in probes), flush=True)
    return names, np.concatenate(probes), blocks, pthr


def build():
    from cpg_repr_benchmark.data.coordinates import encode_cpg_id, normalize_chromosome
    PROC.mkdir(parents=True, exist_ok=True)
    meta = pd.concat([series_meta(p) for p in PLATS]).reset_index(drop=True)
    lab = pd.read_csv(RAW / "paper/reference_labels.csv").rename(columns={"ID": "name", "Methylation Class Name": "methylation_class"})
    meta = meta.merge(lab[["name", "methylation_class", "Batch", "Site", "Diagnosis"]], on="name", how="left")
    meta["set"] = np.where(meta.name.str.startswith("REFERENCE"), "reference", "validation")
    con = sqlite3.connect(DB); loc = pickle.loads(con.execute("SELECT value FROM unnamed WHERE key='homo_sapiens'").fetchone()[0])
    mats = {}
    for plat in PLATS:
        names, probes, blocks, pthr = read_matrix(plat)
        n = len(names); X = np.concatenate([b[0] for b in blocks]); P = np.concatenate([b[1] for b in blocks])
        X[P > pthr] = np.nan
        mats[plat] = (names, probes, X)
    common = np.intersect1d(mats["450K"][1], mats["EPIC"][1])
    recs = []
    for pr in common:
        l = loc.get(pr)
        if l is None: continue
        c, p0 = l.split(":"); ch = normalize_chromosome(c)
        recs.append((pr, ch, int(p0) + 1, encode_cpg_id(ch, int(p0) + 1)))
    mp = pd.DataFrame(recs, columns=["probe_id", "chr", "pos", "cpg_idx"])
    mp = mp[~mp.cpg_idx.duplicated(keep=False)].sort_values("cpg_idx").reset_index(drop=True)  # drop colliding probes
    parts = []; rows = []
    for plat in PLATS:
        names, probes, X = mats[plat]; idx = pd.Series(np.arange(len(probes)), index=probes)[mp.probe_id].to_numpy()
        parts.append(X[idx].T); rows += [(plat, n) for n in names]   # (samples, L)
    B = np.concatenate(parts).astype(np.float32)
    order = pd.DataFrame(rows, columns=["platform", "name"]).merge(meta, on=["platform", "name"], how="left", validate="one_to_one")
    assert order.gsm.notna().all()
    mp["output_column"] = np.arange(len(mp)); mp["mapping_status"] = "mapped_unique"
    mp.to_parquet(PROC / "cpg_mapping.parquet"); order.rename(columns={"gsm": "sample_name", "idat": "array_id"}).to_parquet(PROC / "phenotypes.parquet")
    with h5py.File(PROC / "methylation.h5", "w") as f:
        f.create_dataset("beta", data=B, compression="gzip", compression_opts=1, chunks=(64, 20000))
        f["chrom"] = mp.chr.to_numpy().astype("S5"); f["cpg_idx"] = mp.cpg_idx.to_numpy(np.int64); f["pos"] = mp.pos.to_numpy(np.int64)
        f["sample_name"] = order.gsm.to_numpy().astype("S12")
        f.attrs.update(reference_build="GRCh38", source_accession="GSE140686", detection_pvalue_threshold=0.01,
                       coordinate_convention="1-based position of CpG cytosine", note="450K∩EPIC probes only; 450K+EPIC samples stacked")
    print("built", B.shape, np.isnan(B).mean())


def run(arms, tag, K, seed, min_train=5, val_frac=0.2):
    import harness
    from sklearn.model_selection import train_test_split
    ph = pd.read_parquet(PROC / "phenotypes.parquet")
    with h5py.File(PROC / "methylation.h5") as f:
        chrom = f["chrom"][:].astype(str); pos = f["pos"][:]; B = f["beta"][:]
    ref = ph[ph["set"] == "reference"]
    tr_all = ref[ref.platform == "450K"]; te_all = ref[ref.platform == "EPIC"]
    cnt = tr_all.methylation_class.value_counts()
    keep = [c for c in cnt.index if cnt[c] >= min_train and c in set(te_all.methylation_class)]
    classes = sorted(keep); cmap = {c: i for i, c in enumerate(classes)}
    tr_all = tr_all[tr_all.methylation_class.isin(keep)]; te = te_all[te_all.methylation_class.isin(keep)]
    rs = np.random.RandomState(0)
    itr, iva = train_test_split(tr_all.index.to_numpy(), test_size=val_frac, random_state=0, stratify=tr_all.methylation_class)
    ytr, yva, yte = (ph.loc[i, "methylation_class"].map(cmap).to_numpy() for i in (itr, iva, te.index.to_numpy()))
    data = dict(Xtr=B[itr], ytr=ytr, Xva=B[iva], yva=yva, Xte=B[te.index.to_numpy()], yte=yte,
                keys=harness.chrpos_key(chrom, pos), meta=dict(classes=classes, dropped_train_lt=min_train))
    info = dict(n_classes=len(classes), classes=classes, train=len(itr), val=len(iva), test=len(te),
                dropped_classes={c: dict(n450K=int(cnt.get(c, 0)), nEPIC=int((te_all.methylation_class == c).sum())) for c in set(ref.methylation_class) - set(keep)})
    out = OUT / tag; out.mkdir(parents=True, exist_ok=True); (out / "split_info.json").write_text(json.dumps(info, indent=1))
    print({k: v for k, v in info.items() if k != "dropped_classes"})
    harness.run_all(data, out, seed=seed, K=K, arms=tuple(arms))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "run"])
    ap.add_argument("--arms", default="beta_lr,beta_mlp"); ap.add_argument("--tag", default="K20000"); ap.add_argument("--K", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    build() if a.stage == "build" else run(a.arms.split(","), a.tag, a.K, a.seed)
