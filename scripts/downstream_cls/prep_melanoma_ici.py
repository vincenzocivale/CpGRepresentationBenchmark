#!/usr/bin/env python3
"""GSE175699 melanoma ICI (EPIC, 3 German centers; center = sample-title prefix FFM/B/WUE).
stage `prep`: raw beta csv.gz + series-matrix header -> data/processed/GSE175699/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}
stage `run` : leave-one-center-out, harness.run_all per fold (arms via --arms, K via --K) -> outputs/downstream_cls/melanoma_ici/K<K>/<test_center>/<tag>/
Usage: python prep_melanoma_ici.py prep ; flock ... python prep_melanoma_ici.py run --K 20000 --arms beta_lr beta_mlp --tag beta"""
import argparse, os, pickle, re, sqlite3, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/GSE175699"; PROC = ROOT / "data/processed/GSE175699"
DB = "/data2/home/vcivale/projects/methylation/methylation-fm-benchmark/data/cpgpt/dna_dependencies/illumina_metadata.db"
OUT = ROOT / "outputs/downstream_cls/melanoma_ici"


def header_pheno():
    L = [l.rstrip("\n").split("\t") for l in open(RAW / "meta_full.txt")]  # '!Sample_*' lines of the series matrix
    g = lambda k: [x.strip('"') for x in next(l for l in L if l[0] == k)[1:]]
    d = {"sample": g("!Sample_title"), "gsm": g("!Sample_geo_accession")}
    for l in L:
        if l[0] == "!Sample_characteristics_ch1":
            v = [x.strip('"') for x in l[1:]]; k, _ = v[0].split(": ", 1)
            d[re.sub(r"\W+", "_", k.split(" (")[0]).strip("_").lower()] = [x.split(": ", 1)[1] for x in v]
    p = pd.DataFrame(d); p["center"] = p["sample"].str.replace(r"_\d+$", "", regex=True)
    p["response"] = p["ici_response"]
    p["label"] = p["response"].map({"PD": 0, "DC": 1})  # DC=disease control (1) vs PD (0); UNK -> NaN (excluded)
    return p


def prep():
    p = header_pheno()
    b = pd.read_csv(RAW / "GSE175699_beta_values.csv.gz", index_col=0)
    assert list(b.columns) == p["sample"].tolist()
    c = sqlite3.connect(DB); loc = pickle.loads(c.execute("select value from unnamed where key='homo_sapiens'").fetchone()[0])
    sys.path.insert(0, str(ROOT / "src"))
    from cpg_repr_benchmark.data.coordinates import encode_cpg_id, normalize_chromosome
    rows = []
    for i, pid in enumerate(b.index):
        l = loc.get(pid)
        if l is None: rows.append((i, pid, None, None, pd.NA, pd.NA)); continue
        ch, p0 = l.split(":"); ch = normalize_chromosome(ch); pos = int(p0) + 1
        rows.append((i, pid, l, ch, pos, encode_cpg_id(ch, pos)))
    m = pd.DataFrame(rows, columns=["source_row", "probe_id", "illumina_location", "chr", "pos", "cpg_idx"])
    ok = m["cpg_idx"].notna() & ~m["cpg_idx"].duplicated()  # keep first probe per coordinate
    print("probes", len(m), "mapped", int(m.cpg_idx.notna().sum()), "kept", int(ok.sum()))
    m["output_column"] = pd.array(np.where(ok, np.cumsum(ok) - 1, -1), dtype="Int64"); m.loc[~ok, "output_column"] = pd.NA
    X = b.to_numpy(np.float32).T[:, ok.to_numpy()]
    k = m[ok]; PROC.mkdir(parents=True, exist_ok=True)
    with h5py.File(PROC / "methylation.h5", "w") as f:
        f["beta"] = X; f["cpg_idx"] = k["cpg_idx"].astype("int64").to_numpy(); f["pos"] = k["pos"].astype("int64").to_numpy()
        f["chrom"] = k["chr"].astype(str).to_numpy().astype("S"); f["sample_name"] = p["sample"].to_numpy().astype("S")
        f.attrs["source_accession"] = "GSE175699"; f.attrs["reference_build"] = "GRCh38"
    p.to_parquet(PROC / "phenotypes.parquet"); m.to_parquet(PROC / "cpg_mapping.parquet")
    print(X.shape, p.groupby(["center", "response"]).size())


def run(a):
    sys.path.insert(0, str(Path(__file__).parent)); import harness
    p = pd.read_parquet(PROC / "phenotypes.parquet")
    with h5py.File(PROC / "methylation.h5") as f: X = f["beta"][:]; ch = f["chrom"][:].astype(str); pos = f["pos"][:]
    # workaround: harness.chrpos_key cannot parse chrM (a few probes); drop non-autosomal/XY loci
    keep = np.isin(np.char.replace(ch.astype(str), 'chr', ''), [str(i) for i in range(1, 23)] + ['X', 'Y']); X = X[:, keep]
    keys = harness.chrpos_key(ch[keep], pos[keep])
    lab = p["label"].notna().to_numpy(); y = p["label"].fillna(-1).astype(int).to_numpy()
    for tc in ["FFM", "B", "WUE"]:
        te = np.where(lab & (p.center == tc).to_numpy())[0]; pool = np.where(lab & (p.center != tc).to_numpy())[0]
        rng = np.random.default_rng(0); va = []
        for c in (0, 1):  # stratified 25% of the training pool as val
            idx = rng.permutation(pool[y[pool] == c]); va += list(idx[: max(2, round(0.25 * len(idx)))])
        va = np.array(sorted(va)); tr = np.array(sorted(set(pool) - set(va)))
        print(tc, "train", len(tr), np.bincount(y[tr]), "val", len(va), np.bincount(y[va]), "test", len(te), np.bincount(y[te]), flush=True)
        d = dict(Xtr=X[tr], ytr=y[tr], Xva=X[va], yva=y[va], Xte=X[te], yte=y[te], keys=keys,
                 meta=dict(test_center=tc, test_samples=p["sample"].iloc[te].tolist()))
        harness.run_all(d, OUT / f"K{a.K}" / tc / a.tag, seed=0, K=a.K, select="var", n_trials=6, arms=tuple(a.arms))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["prep", "run"])
    ap.add_argument("--K", type=int, default=20000); ap.add_argument("--arms", nargs="+"); ap.add_argument("--tag", default="all")
    a = ap.parse_args(); prep() if a.stage == "prep" else run(a)
