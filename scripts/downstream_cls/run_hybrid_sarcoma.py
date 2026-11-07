"""Hybrid-model arms on GSE140686 (Protocol A: train/val 450K reference, test EPIC reference), full-n and low-n (per-class subsample of TRAIN)."""
import argparse, json, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts/downstream_cls"))
import harness, hybrid
from sklearn.model_selection import train_test_split

PROC = ROOT / "data/processed/GSE140686"; OUT = ROOT / "outputs/downstream_cls/sarcoma_GSE140686/hybrid"

def load(min_train=5, val_frac=0.2):
    ph = pd.read_parquet(PROC / "phenotypes.parquet")
    with h5py.File(PROC / "methylation.h5") as f: chrom = f["chrom"][:].astype(str); pos = f["pos"][:]; B = f["beta"][:]
    ref = ph[ph["set"] == "reference"]; tr_all = ref[ref.platform == "450K"]; te_all = ref[ref.platform == "EPIC"]
    cnt = tr_all.methylation_class.value_counts()
    keep = sorted(c for c in cnt.index if cnt[c] >= min_train and c in set(te_all.methylation_class)); cmap = {c: i for i, c in enumerate(keep)}
    tr_all = tr_all[tr_all.methylation_class.isin(keep)]; te = te_all[te_all.methylation_class.isin(keep)]
    itr, iva = train_test_split(tr_all.index.to_numpy(), test_size=val_frac, random_state=0, stratify=tr_all.methylation_class)
    y = lambda i: ph.loc[i, "methylation_class"].map(cmap).to_numpy()
    return dict(Xtr=B[itr], ytr=y(itr), Xva=B[iva], yva=y(iva), Xte=B[te.index.to_numpy()], yte=y(te.index.to_numpy()), keys=harness.chrpos_key(chrom, pos), meta=dict(classes=keep))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ns", default="full,20,10,5"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--K", type=int, default=20000)
    a = ap.parse_args(); d = load()
    for n in a.ns.split(","):
        dd = dict(d)
        if n != "full": dd["Xtr"], dd["ytr"] = hybrid.subsample_per_class(d["Xtr"], d["ytr"], int(n), a.seed)
        print("n/class =", n, "train", len(dd["ytr"]), flush=True)
        hybrid.run_hybrid(dd, OUT / f"n{n}", seed=a.seed, K=a.K)
