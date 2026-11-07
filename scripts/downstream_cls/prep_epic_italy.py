#!/usr/bin/env python
"""GSE51032 (EPIC-Italy, pre-diagnostic blood 450K) -> processed triple -> downstream_cls harness.

Stages:  python prep_epic_italy.py convert        # raw series matrix -> data/processed/GSE51032/{methylation.h5,phenotypes.parquet,cpg_mapping.parquet}
         python prep_epic_italy.py split          # writes split + confounding report (no model)
         python prep_epic_italy.py run --arms beta_lr beta_mlp [--task primary|breast] [--K 20000] [--tag x]
Protocol: no public external cohort -> IN-COHORT batch-aware split: whole Sentrix chips (6-10 digit chip ID in GEO title)
are assigned to train/val/test (60/20/20 by chips, stratified-ish by random chip order with a fixed seed). Not external.
"""
import argparse, csv, gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data")); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/downstream_cls"))
RAW = ROOT / "data/raw/GSE51032/GSE51032_series_matrix.txt.gz"
PROC = ROOT / "data/processed/GSE51032"
OUT = ROOT / "outputs/downstream_cls/epic_italy"
DB = Path("/data2/home/vcivale/projects/methylation/methylation-fm-benchmark/data/cpgpt/dna_dependencies/illumina_metadata.db")


def parse_meta():
    rows = {}; chars = []
    with gzip.open(RAW, "rt") as h:
        for line in h:
            if line.startswith("!series_matrix_table_begin"): break
            if line.startswith("!Sample_"):
                p = next(csv.reader([line], delimiter="\t")); k = p[0]
                if k == "!Sample_characteristics_ch1": chars.append(p[1:])
                else: rows[k] = p[1:]
    df = pd.DataFrame({"sample_name": rows["!Sample_geo_accession"], "geo_title": rows["!Sample_title"]})
    df["sentrix_id"] = df.geo_title.str.split("_").str[0]; df["sentrix_pos"] = df.geo_title.str.split("_").str[1]
    df["geo_order"] = np.arange(len(df))
    for r in chars:
        for i, v in enumerate(r):
            if ":" in v:
                k, val = v.split(":", 1); k = k.strip().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
                if k not in df: df[k] = None
                df.loc[i, k] = val.strip()
    df["age"] = pd.to_numeric(df["age"]); df["time_to_diagnosis"] = pd.to_numeric(df["time_to_diagnosis"])
    c = df["cancer_type_icd_10"].fillna("")
    df["cancer_group"] = np.where(c == "", "control", np.where(c.str.startswith("C50"), "breast", np.where(c.str.startswith(("C18", "C19", "C20")), "colorectal", "other")))
    df["disease_label"] = (df.cancer_group != "control").astype(int)  # later cancer = 1
    return df


def convert():
    from prepare_gse40279 import _load_pickled_key, build_probe_mapping
    PROC.mkdir(parents=True, exist_ok=True)
    ph = parse_meta()
    probes, mats = [], []
    with gzip.open(RAW, "rt") as h:
        for line in h:
            if line.startswith("!series_matrix_table_begin"): break
        hdr = next(h).rstrip("\n").split("\t"); names = [x.strip('"') for x in hdr[1:]]
        assert names == ph.sample_name.tolist(), "sample order mismatch"
        for line in h:
            if line.startswith("!series_matrix_table_end"): break
            t = line.rstrip("\n").split("\t")
            probes.append(t[0].strip('"'))
            mats.append(np.array([float(x) if x not in ("", "NA", "null", "NaN") else np.nan for x in t[1:]], np.float32))
    B = np.stack(mats); del mats  # probes x samples
    print("raw matrix", B.shape, "nan frac", np.isnan(B).mean())
    mp = build_probe_mapping(probes, _load_pickled_key(DB, "homo_sapiens"))
    ok = mp.cpg_idx.notna().to_numpy()
    first = mp[ok].drop_duplicates("cpg_idx").sort_values("output_column")
    ncol = len(first); out = np.zeros((len(ph), ncol), np.float32)
    col = mp.output_column.fillna(-1).astype(int).to_numpy()
    single = ok & (mp.aggregation_group_size.to_numpy() == 1)
    out[:, col[single]] = B[single].T
    dup = ok & ~single
    if dup.any():
        d = pd.DataFrame(B[dup].T); d.columns = col[dup]
        g = d.T.groupby(level=0).mean().T  # nanmean over probes at same coordinate
        out[:, g.columns.to_numpy()] = g.to_numpy(np.float32)
    with h5py.File(PROC / "methylation.h5", "w") as f:
        f.create_dataset("beta", data=out, chunks=(len(ph), 4096), compression="gzip", compression_opts=1)
        f.create_dataset("cpg_idx", data=first.cpg_idx.astype("int64").to_numpy())
        f.create_dataset("chrom", data=first.chr.astype(str).to_numpy().astype("S"))
        f.create_dataset("pos", data=first.pos.astype("int64").to_numpy())
        f.create_dataset("sample_name", data=ph.sample_name.to_numpy().astype("S"))
        f.attrs.update(reference_build="GRCh38", coordinate_convention="1-based position of CpG cytosine", cpg_namespace="grch38_cpg_cytosine_1based_v1", source_accession="GSE51032")
    ph.to_parquet(PROC / "phenotypes.parquet", index=False); mp.to_parquet(PROC / "cpg_mapping.parquet", index=False)
    (PROC / "qc.json").write_text(json.dumps({"n_samples": len(ph), "n_loci": int(ncol), "n_probes": len(probes), "mapped_probes": int(ok.sum()),
        "beta_min": float(np.nanmin(out)), "beta_max": float(np.nanmax(out)), "missing_frac": float(np.isnan(out).mean()), "groups": ph.cancer_group.value_counts().to_dict()}, indent=1))
    print((PROC / "qc.json").read_text())


def make_split(ph, seed=0):
    """Whole-chip 60/20/20: shuffle chips (fixed seed), greedily assign to test, val, train to hit sample targets."""
    rng = np.random.default_rng(seed); chips = ph.sentrix_id.unique(); rng.shuffle(chips)
    sizes = ph.groupby("sentrix_id").size(); n = len(ph); tgt = {"test": 0.2 * n, "val": 0.2 * n}
    assign, cnt = {}, {"test": 0, "val": 0, "train": 0}
    for c in chips:
        s = "test" if cnt["test"] < tgt["test"] else "val" if cnt["val"] < tgt["val"] else "train"
        assign[c] = s; cnt[s] += sizes[c]
    return ph.sentrix_id.map(assign).to_numpy()


def confounding_report(ph, split):
    from scipy import stats
    r = {}
    ch = ph.groupby("sentrix_id").disease_label.agg(["mean", "size"])
    r["n_chips"] = int(len(ch)); r["chip_size_median"] = float(ch["size"].median())
    ct = pd.crosstab(ph.sentrix_id, ph.disease_label)
    r["chip_vs_label_chi2_p"] = float(stats.chi2_contingency(ct)[1])
    r["chip_case_frac_sd_observed"] = float(ch["mean"].std())
    # permutation expectation of sd of chip case fraction under random label
    rng = np.random.default_rng(0); lab = ph.disease_label.to_numpy(); sds = []
    for _ in range(300):
        pl = rng.permutation(lab); sds.append(pd.Series(pl).groupby(ph.sentrix_id.to_numpy()).mean().std())
    r["chip_case_frac_sd_permuted_mean"] = float(np.mean(sds))
    r["geo_order_vs_label_spearman"] = [float(x) for x in stats.spearmanr(ph.geo_order, ph.disease_label)]
    r["sentrix_row_vs_label_chi2_p"] = float(stats.chi2_contingency(pd.crosstab(ph.sentrix_pos, ph.disease_label))[1])
    r["sentrix_id_numeric_vs_label_spearman"] = [float(x) for x in stats.spearmanr(ph.sentrix_id.astype("int64"), ph.disease_label)]
    r["age_by_label"] = ph.groupby("disease_label").age.mean().to_dict()
    r["sex_by_label"] = pd.crosstab(ph.gender, ph.disease_label).to_dict()
    r["age_auc_label"] = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(ph.disease_label, ph.age))
    r["split_sizes"] = pd.Series(split).value_counts().to_dict()
    r["split_label_balance"] = pd.crosstab(split, ph.disease_label).to_dict()
    r["split_group_counts"] = pd.crosstab(split, ph.cancer_group).to_dict()
    r["split_age_mean"] = ph.groupby(split).age.mean().to_dict()
    r["split_sex_F_frac"] = (ph.gender == "F").groupby(split).mean().to_dict()
    r["time_to_dx_by_group"] = ph.groupby("cancer_group").time_to_diagnosis.describe().to_dict()
    return r


def split_cmd():
    ph = pd.read_parquet(PROC / "phenotypes.parquet"); sp = make_split(ph)
    rep = confounding_report(ph, sp); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confounding_report.json").write_text(json.dumps(rep, indent=1, default=str)); print(json.dumps(rep, indent=1, default=str))
    pd.DataFrame({"sample_name": ph.sample_name, "sentrix_id": ph.sentrix_id, "split": sp}).to_csv(OUT / "split.csv", index=False)


def run_cmd(a):
    import harness
    ph = pd.read_parquet(PROC / "phenotypes.parquet"); sp = make_split(ph)
    with h5py.File(PROC / "methylation.h5") as f:
        X = f["beta"][:]; chrom = f["chrom"][:].astype(str); pos = f["pos"][:]
    nm = chrom != 'chrM'  # harness.chrpos_key cannot encode chrM (workaround, dataset-local): drop those loci
    X, chrom, pos = X[:, nm], chrom[nm], pos[nm]
    keys = harness.chrpos_key(chrom, pos)
    if a.task == "primary":
        keep = np.ones(len(ph), bool); y = ph.disease_label.to_numpy(); desc = "later-cancer(1) vs cancer-free(0)"
    elif a.task == "breastF":  # breast cases are all female, controls include 84 men -> sex confound; restrict to women
        keep = (ph.cancer_group.isin(["breast", "control"]) & (ph.gender == "F")).to_numpy(); y = (ph.cancer_group == "breast").astype(int).to_numpy(); desc = "breast(1) vs cancer-free(0), women only"
    else:
        keep = (ph.cancer_group.isin(["breast", "control"])).to_numpy(); y = (ph.cancer_group == "breast").astype(int).to_numpy(); desc = "breast(1) vs cancer-free(0); other cancers excluded"
    d = {"keys": keys, "meta": {"dataset": "GSE51032", "task": desc, "split": "in-cohort whole-chip 60/20/20 (not external)"}}
    for s, nm in (("train", "tr"), ("val", "va"), ("test", "te")):
        m = keep & (sp == s); d["X" + nm] = X[m]; d["y" + nm] = y[m]
    print({k: (v.shape if hasattr(v, "shape") else v) for k, v in d.items()}, "pos rate", [d["y" + n].mean() for n in ("tr", "va", "te")])
    out = OUT / (a.task + (f"_{a.tag}" if a.tag else ""))
    harness.run_all(d, out, seed=a.seed, K=a.K, select="var", n_trials=a.n_trials, arms=tuple(a.arms))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["convert", "split", "run"])
    ap.add_argument("--arms", nargs="+", default=["beta_lr", "beta_mlp"]); ap.add_argument("--task", default="primary", choices=["primary", "breast", "breastF"])
    ap.add_argument("--K", type=int, default=20000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n_trials", type=int, default=6); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"convert": convert, "split": split_cmd, "run": lambda: run_cmd(a)}[a.cmd]()
