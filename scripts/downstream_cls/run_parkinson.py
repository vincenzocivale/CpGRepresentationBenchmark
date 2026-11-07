"""Parkinson fold runner. usage: run_parkinson.py <fold: fwd|rev> <stage: beta|rest|report> [K]
fwd: train GSE145361 (val = stratified 15%) -> test GSE111629 ; rev: train GSE111629 -> test GSE145361."""
import sys, json
from pathlib import Path
import h5py, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import harness
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = harness.ROOT
fold, stage = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
TR, TE = ("GSE145361", "GSE111629") if fold == "fwd" else ("GSE111629", "GSE145361")
OUT = ROOT / f"outputs/downstream_cls/parkinson/{fold}_K{K}"


def load(acc):
    with h5py.File(ROOT / f"data/processed/{acc}/methylation.h5") as f:
        return f["beta"][:], f["cpg_idx"][:], f["chrom"][:].astype(str), f["pos"][:]


def data():
    Xa, ia, ca, pa = load(TR); Xb, ib, cb, pb = load(TE)
    common, ja, jb = np.intersect1d(ia, ib, return_indices=True)  # same array -> identical, kept explicit
    ya = pd.read_parquet(ROOT / f"data/processed/{TR}/phenotypes.parquet")["disease_label"].to_numpy()
    yb = pd.read_parquet(ROOT / f"data/processed/{TE}/phenotypes.parquet")["disease_label"].to_numpy()
    Xa, Xb = Xa[:, ja], Xb[:, jb]
    itr, iva = train_test_split(np.arange(len(ya)), test_size=0.15, stratify=ya, random_state=0)
    ok = ~np.isin(ca[ja], ["chrM", "chrMT", "M"])  # harness key convention has no chrM
    Xa, Xb, ja, ca, pa = Xa[:, ok], Xb[:, ok], ja[ok], ca[ja][ok], pa[ja][ok]
    keys = harness.chrpos_key(ca, pa)
    return dict(Xtr=Xa[itr], ytr=ya[itr], Xva=Xa[iva], yva=ya[iva], Xte=Xb, yte=yb, keys=keys,
                meta={"train": TR, "test": TE, "n_common_loci": int(len(common))})


if stage in ("beta", "rest"):
    arms = ("beta_lr", "beta_mlp") if stage == "beta" else ("set_idemb", "set_perm", "set_func", "set_cpgpt")
    d = OUT / stage
    harness.run_all(data(), d, seed=0, K=K, arms=arms)
else:
    res = {}
    for s in ("beta", "rest"):
        j = json.loads((OUT / s / "results_seed0.json").read_text()); res.update(j["arms"])
    y = np.load(OUT / "rest/y_test.npy")
    P = {a: np.load(OUT / ("beta" if a.startswith("beta") else "rest") / f"proba_{a}_seed0.npy")[:, 1] for a in res}
    rng = np.random.default_rng(0); idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    idx = [i for i in idx if len(np.unique(y[i])) == 2]
    auc = lambda p, i: roc_auc_score(y[i], p[i])
    bestb = max(("beta_lr", "beta_mlp"), key=lambda a: res[a]["val_primary"])
    def delta(a, b):
        v = np.array([auc(P[a], i) - auc(P[b], i) for i in idx]); d0 = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b])
        return d0, *np.percentile(v, [2.5, 97.5])
    comps = {f"set_func - best_beta({bestb}; by val)": ("set_func", bestb)}
    comps.update({f"set_func - {b}": ("set_func", b) for b in ("beta_lr", "beta_mlp", "set_perm", "set_idemb", "set_cpgpt")})
    lines = [f"### fold {fold}: train {TR} -> test {TE}, K={K}\n", "| arm | val AUC | test AUC | 95% CI | bal_acc |", "|---|---|---|---|---|"]
    for a, r in res.items():
        lines.append(f"| {a} | {r['val_primary']:.3f} | {r['test']['auc']:.3f} | [{r['test_primary_ci95'][0]:.3f}, {r['test_primary_ci95'][1]:.3f}] | {r['test']['bal_acc']:.3f} |")
    lines += ["", "Paired bootstrap on test AUC (2000 resamples):", "", "| comparison | delta | 95% CI |", "|---|---|---|"]
    dd = {}
    for k, (a, b) in comps.items():
        d0, lo, hi = delta(a, b); dd[k] = (d0, lo, hi); lines.append(f"| {k} | {d0:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    help_ = all(dd[k][0] >= 0.02 and dd[k][1] > 0 for k in (list(comps)[0], "set_func - set_perm", "set_func - set_idemb"))
    fc = dd["set_func - set_cpgpt"][0] >= 0.02 and dd["set_func - set_cpgpt"][1] > 0
    lines += ["", f"Rule: representation helps = {help_}; func > cpgpt = {fc}"]
    (OUT / "table.md").write_text("\n".join(lines)); print("\n".join(lines))
