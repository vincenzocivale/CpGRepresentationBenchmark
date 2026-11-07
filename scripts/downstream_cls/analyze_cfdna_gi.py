"""Paired bootstrap + table for cfdna_gi. Usage: python analyze_cfdna_gi.py [subdir_beta subdir_sets]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
O = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark/outputs/downstream_cls/cfdna_gi")
dirs = sys.argv[1:] or ["beta", "sets"]
res, P = {}, {}
for d in dirs:
    r = json.load(open(O / d / "results_seed0.json")); res.update(r["arms"]); K = r["K"]; n = r["n"]
    for a in r["arms"]: P[a] = np.load(O / d / f"proba_{a}_seed0.npy")[:, 1]
y = np.load(O / dirs[0] / "y_test.npy") if (O / dirs[0] / "y_test.npy").exists() else np.load(O / dirs[-1] / "y_test.npy")
ph = pd.read_parquet("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark/data/processed/GSE149438/phenotypes.parquet")
rows = [dict(arm=a, val_auc=v["val_primary"], test_auc=v["test"]["auc"], ci_lo=v["test_primary_ci95"][0], ci_hi=v["test_primary_ci95"][1],
             bal_acc=v["test"]["bal_acc"], auprc=v["test"]["auprc"]) for a, v in res.items()]
tab = pd.DataFrame(rows).set_index("arm"); print(f"K={K} n={n}"); print(tab.round(3).to_string())
rng = np.random.default_rng(0); B = 2000; idx = []
while len(idx) < B:
    i = rng.integers(0, len(y), len(y))
    if len(np.unique(y[i])) == 2: idx.append(i)
auc = lambda s, i: roc_auc_score(y[i], s[i])
dist = {a: np.array([auc(P[a], i) for i in idx]) for a in P}
out = {}
def cmp(name, A, Bn):
    d = dist[A] - dist[Bn]; out[name] = (float(roc_auc_score(y, P[A]) - roc_auc_score(y, P[Bn])), *np.percentile(d, [2.5, 97.5]))
if all(a in P for a in ("beta_lr", "beta_mlp")):
    bb = max(("beta_lr", "beta_mlp"), key=lambda a: roc_auc_score(y, P[a]))
    if "set_func" in P: cmp(f"set_func - best_beta({bb})", "set_func", bb)
for o in ("set_perm", "set_idemb", "set_cpgpt"):
    if "set_func" in P and o in P: cmp(f"set_func - {o}", "set_func", o)
dd = pd.DataFrame(out, index=["delta", "ci_lo", "ci_hi"]).T; print(dd.round(3).to_string())
if "set_func" in P:
    crit = lambda r: r.delta >= 0.02 and r.ci_lo > 0
    names = [k for k in dd.index if "best_beta" in k or "perm" in k or "idemb" in k]
    print("helps:", all(crit(dd.loc[k]) for k in names if k in dd.index), "| func>cpgpt:", bool(crit(dd.loc["set_func - set_cpgpt"])) if "set_func - set_cpgpt" in dd.index else None)
# per cancer type AUC vs controls (descriptive)
pt = []
for g in ["CRC", "HCC", "PDAC", "ESCC", "GC", "EAC"]:
    m = (ph.label_group == g) | (ph.label_group == "Normal"); m = m.to_numpy()
    pt.append({"type": g, "n_cancer": int((ph.label_group == g).sum()), **{a: roc_auc_score(y[m], P[a][m]) for a in P}})
pt = pd.DataFrame(pt).set_index("type"); print(pt.round(3).to_string())
tab.to_csv(O / "table_test.csv"); dd.to_csv(O / "paired_bootstrap.csv"); pt.to_csv(O / "per_cancer_type_auc.csv")
