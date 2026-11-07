"""Schizophrenia (whole blood, 450K) leave-one-cohort-out for downstream_cls.
Cohorts: GSE80417 (phase1, Aberdeen), GSE84727 (phase2, UCL), GSE147221 (phase3, Dublin, already prepared).
Step 1 `convert` (CPU): GEO normalised-beta CSV -> data/processed/<ACC>/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}
Step 2 `run --test GSE147221 [--arms ...] [--tag x]` : train on the other two (val = stratified 20% of train cohorts), test on the held-out one.
Usage: python scripts/downstream_cls/prep_schizophrenia.py convert|run ...
"""
import argparse, csv, gzip, json, pickle, re, sqlite3, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = "/data2/home/vcivale/projects/methylation/methylation-fm-benchmark/data/cpgpt/dna_dependencies/illumina_metadata.db"
COH = ["GSE80417", "GSE84727", "GSE147221"]
BETA = {"GSE80417": "GSE80417_normalizedBetas.csv.gz", "GSE84727": "GSE84727_normalisedBetas.csv.gz"}
OUT = ROOT / "outputs/downstream_cls/schizophrenia"
CODE = {**{str(i): i for i in range(1, 23)}, "X": 23, "Y": 24}


def parse_series(acc):
    rows, ch = {}, []
    with gzip.open(ROOT / f"data/raw/{acc}/{acc}_series_matrix.txt.gz", "rt") as h:
        for r in csv.reader(h, delimiter="\t"):
            if r and r[0] in ("!Sample_title", "!Sample_geo_accession", "!Sample_description", "!Sample_source_name_ch1"):
                rows.setdefault(r[0], r[1:])
            elif r and r[0] == "!Sample_characteristics_ch1":
                ch.append(r[1:])
    df = pd.DataFrame({"sample_name": rows["!Sample_geo_accession"], "geo_title": rows["!Sample_title"]})
    if acc == "GSE80417":
        df["array_id"] = rows["!Sample_description"]
    for c in ch:
        k, _ = c[0].split(":", 1)
        df[k.strip().lower().replace(" ", "_")] = [x.split(":", 1)[1].strip() for x in c]
    if acc == "GSE84727":
        df["array_id"] = df.pop("sentrixids")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["disease_label"] = (pd.to_numeric(df["disease_status"]) == 2).astype(int)  # 1=control, 2=case (verified vs source_name)
    return df


def convert(acc):
    pdir = ROOT / f"data/processed/{acc}"; pdir.mkdir(parents=True, exist_ok=True)
    ph = parse_series(acc)
    X = pd.read_csv(ROOT / f"data/raw/{acc}/{BETA[acc]}", index_col=0)
    assert set(X.columns) == set(ph.array_id), "array id mismatch"
    ph["included"] = True; ph["exclusion_reason"] = None
    assert ph.array_id.is_unique and ph.geo_title.is_unique
    X = X[ph.array_id.tolist()]
    db = sqlite3.connect(DB); loc = pickle.loads(db.execute("select value from unnamed where key='homo_sapiens'").fetchone()[0])
    probes = X.index.astype(str)
    L = [loc.get(p) for p in probes]
    ok = np.array([l is not None and l.split(":")[0] in CODE for l in L])
    chrom = np.array([l.split(":")[0] if o else "" for l, o in zip(L, ok)])
    pos = np.array([int(l.split(":")[1]) + 1 if o else 0 for l, o in zip(L, ok)])
    idx = np.where(ok, np.array([CODE.get(c, 0) for c in chrom], np.int64) * 10**9 + pos, -1)
    mp = pd.DataFrame({"source_row": np.arange(len(probes)), "probe_id": probes, "chr": chrom, "pos": pos, "cpg_idx": idx})
    mp = mp[ok].copy()
    V = X.to_numpy(np.float32)[ok]
    g = pd.DataFrame(V.T.astype(np.float32)); g.columns = mp.cpg_idx.values
    g = g.T.groupby(level=0).mean().T if mp.cpg_idx.duplicated().any() else g   # duplicate coordinates: mean
    cid = g.columns.to_numpy(np.int64); order = np.argsort(cid); cid = cid[order]; B = g.to_numpy(np.float32)[:, order]
    with h5py.File(pdir / "methylation.h5", "w") as f:
        f.create_dataset("beta", data=B, compression="lzf", chunks=(1, 4096)); f.create_dataset("cpg_idx", data=cid)
        f.create_dataset("chrom", data=np.array([f"chr{c // 10**9}" for c in cid], dtype=object), dtype=h5py.string_dtype())
        f.create_dataset("pos", data=cid % 10**9); f.create_dataset("sample_name", data=ph.sample_name.to_numpy(object), dtype=h5py.string_dtype())
        f.attrs["source_accession"] = acc; f.attrs["reference_build"] = "GRCh38"
    ph.to_parquet(pdir / "phenotypes.parquet"); mp.to_parquet(pdir / "cpg_mapping.parquet")
    print(acc, B.shape, ph.disease_label.value_counts().to_dict(), "nan frac", float(np.isnan(B).mean()))


def load(acc):
    ph = pd.read_parquet(ROOT / f"data/processed/{acc}/phenotypes.parquet")
    with h5py.File(ROOT / f"data/processed/{acc}/methylation.h5") as f:
        names = f["sample_name"][:].astype(str); ids = f["cpg_idx"][:]; B = f["beta"][:]
    key = "sample_name" if set(names) <= set(ph.sample_name) else "array_id"   # GSE147221 h5 is keyed by array_id
    ph = ph.set_index(key).loc[names].reset_index()
    keep = (ph.included.to_numpy(bool)) & ph.disease_label.notna().to_numpy()
    o = np.argsort(ids)
    return B[keep][:, o], ph[keep].reset_index(drop=True), ids[o]


def run(test, arms, tag, K, seed=0):
    from sklearn.model_selection import train_test_split
    sys.path.insert(0, str(ROOT / "scripts/downstream_cls")); import harness
    trn = [c for c in COH if c != test]
    D = {c: load(c) for c in trn + [test]}
    common = np.array(sorted(set.intersection(*[set(D[c][2].tolist()) for c in D])))
    sel = lambda c: D[c][0][:, np.searchsorted(D[c][2], common)]
    for c in D: assert (np.diff(D[c][2]) > 0).all()
    X = np.concatenate([sel(c) for c in trn]); y = np.concatenate([D[c][1].disease_label.to_numpy(int) for c in trn])
    co = np.concatenate([[c] * len(D[c][1]) for c in trn])
    strat = np.char.add(co.astype(str), y.astype(str))
    itr, iva = train_test_split(np.arange(len(y)), test_size=0.2, stratify=strat, random_state=0)
    data = dict(Xtr=X[itr], ytr=y[itr], Xva=X[iva], yva=y[iva], Xte=sel(test), yte=D[test][1].disease_label.to_numpy(int), keys=common,
                meta=dict(task="schizophrenia", test=test, train=trn, n_common_cpg=len(common)))
    print({k: v.shape for k, v in data.items() if hasattr(v, "shape")}, flush=True)
    od = OUT / f"test_{test}_K{K}" / tag
    return harness.run_all(data, od, seed=seed, K=K, arms=arms)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd"); a.add_argument("--test", default="GSE147221"); a.add_argument("--arms", default="beta_lr,beta_mlp")
    a.add_argument("--tag", default="beta"); a.add_argument("--K", type=int, default=20000); a.add_argument("--accs", default="GSE80417,GSE84727")
    n = a.parse_args()
    if n.cmd == "convert": [convert(x) for x in n.accs.split(",")]
    else: run(n.test, tuple(n.arms.split(",")), n.tag, n.K)
