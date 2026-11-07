"""Hybrid (free linear + embedding-generated weights) on Parkinson / schizophrenia, multi-seed.
usage: run_hybrid_multi.py <parkinson_fwd|parkinson_rev|schiz_GSE147221|schiz_GSE80417|schiz_GSE84727> [--seeds 0,1,2,3,4]
Seed varies: stratified val split of the TRAIN cohort(s), tuning draws, init. Test cohort fixed. Results: outputs/downstream_cls/hybrid_multi/<task>/seed<k>/"""
import argparse, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).parent))
import harness, hybrid
ROOT = harness.ROOT; OUT = ROOT / "outputs/downstream_cls/hybrid_multi"

def park_load(acc):
    with h5py.File(ROOT / f"data/processed/{acc}/methylation.h5") as f: return f["beta"][:], f["cpg_idx"][:], f["chrom"][:].astype(str), f["pos"][:]

def build_parkinson(fold):
    TR, TE = ("GSE145361", "GSE111629") if fold == "fwd" else ("GSE111629", "GSE145361")
    Xa, ia, ca, pa = park_load(TR); Xb, ib, cb, pb = park_load(TE)
    common, ja, jb = np.intersect1d(ia, ib, return_indices=True)
    ya = pd.read_parquet(ROOT / f"data/processed/{TR}/phenotypes.parquet")["disease_label"].to_numpy()
    yb = pd.read_parquet(ROOT / f"data/processed/{TE}/phenotypes.parquet")["disease_label"].to_numpy()
    ok = ~np.isin(ca[ja], ["chrM", "chrMT", "M"])
    Xa, Xb = Xa[:, ja][:, ok], Xb[:, jb][:, ok]; keys = harness.chrpos_key(ca[ja][ok], pa[ja][ok])
    strat = ya
    def split(seed):
        itr, iva = train_test_split(np.arange(len(ya)), test_size=0.15, stratify=strat, random_state=seed)
        return dict(Xtr=Xa[itr], ytr=ya[itr], Xva=Xa[iva], yva=ya[iva], Xte=Xb, yte=yb, keys=keys, meta=dict(train=TR, test=TE))
    return split

def build_schiz(test):
    sys.path.insert(0, str(ROOT / "scripts/downstream_cls")); import prep_schizophrenia as ps
    trn = [c for c in ps.COH if c != test]; D = {c: ps.load(c) for c in trn + [test]}
    common = np.array(sorted(set.intersection(*[set(D[c][2].tolist()) for c in D])))
    sel = lambda c: D[c][0][:, np.searchsorted(D[c][2], common)]
    X = np.concatenate([sel(c) for c in trn]); y = np.concatenate([D[c][1].disease_label.to_numpy(int) for c in trn])
    co = np.concatenate([[c] * len(D[c][1]) for c in trn]); strat = np.char.add(co.astype(str), y.astype(str))
    Xte, yte = sel(test), D[test][1].disease_label.to_numpy(int)
    def split(seed):
        itr, iva = train_test_split(np.arange(len(y)), test_size=0.2, stratify=strat, random_state=seed)
        return dict(Xtr=X[itr], ytr=y[itr], Xva=X[iva], yva=y[iva], Xte=Xte, yte=yte, keys=common, meta=dict(train=trn, test=test))
    return split

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--K", type=int, default=20000)
    a = ap.parse_args()
    split = build_parkinson(a.task.split("_")[1]) if a.task.startswith("parkinson") else build_schiz(a.task.split("_")[1])
    for s in map(int, a.seeds.split(",")):
        if (OUT / a.task / f"seed{s}" / f"results_seed{s}.json").exists(): continue
        print(a.task, "seed", s, flush=True)
        hybrid.run_hybrid(split(s), OUT / a.task / f"seed{s}", seed=s, K=a.K, n_trials=12)
