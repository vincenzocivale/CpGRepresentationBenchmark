"""Merge results + paired bootstrap on test for MDD folds -> prints markdown tables (pasted into REPORT.md)."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
O = Path(__file__).resolve().parents[2] / "outputs/downstream_cls/mdd"
ARMS = ["beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"]

def fold(test):
    R, P = {}, {}
    for tag in ("K20000_beta", "K20000_set"):
        d = O / f"test_{test}_{tag}"; r = json.load(open(d / "results_seed0.json"))
        R.update(r["arms"]); y = np.load(d / "y_test.npy")
        for a in r["arms"]: P[a] = np.load(d / f"proba_{a}_seed0.npy")[:, 1]
    return R, P, y, r

def boot(y, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    while len(d) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, [2.5, 97.5])

for test in sys.argv[1:]:
    R, P, y, r = fold(test)
    print(f"\n### Fold: test = {test}  (n train/val/test = {r['n']}, K = {r['K']})\n")
    print("| arm | val AUC | test AUC | 95% CI | test bal_acc |\n|---|---|---|---|---|")
    for a in ARMS:
        x = R[a]; ci = x["test_primary_ci95"]
        print(f"| {a} | {x['val_primary']:.3f} | {x['test']['primary']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {x['test']['bal_acc']:.3f} |")
    bb = max(["beta_lr", "beta_mlp"], key=lambda a: R[a]["test"]["primary"])
    print(f"\nPaired bootstrap (2000 resamples of test samples), set_func minus X (AUC); best beta-only chosen on TEST (conservative) = {bb}:\n")
    print("| comparison | delta | 95% CI |\n|---|---|---|")
    for nm, o in [(f"best beta-only ({bb})", bb), ("set_perm", "set_perm"), ("set_idemb", "set_idemb"), ("set_cpgpt", "set_cpgpt")]:
        d, ci = boot(y, P["set_func"], P[o]); print(f"| set_func - {nm} | {d:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
