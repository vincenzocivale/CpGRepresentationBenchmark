import json, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
O = Path("outputs/downstream_cls/epic_italy"); ARMS = ["beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"]
def load(task):
    R, D = {}, {}
    for d in [O / task] + ([O / (task + "_set")] if (O / (task + "_set")).exists() else []):
        r = json.load(open(d / "results_seed0.json")); R.update(r["arms"]); R["_n"] = r["n"]; R["_K"] = r["K"]
        for a in r["arms"]: D[a] = np.load(d / f"proba_{a}_seed0.npy")
        y = np.load(d / "y_test.npy")
    return R, D, y
def P1(p): return p[:, 1] if p.ndim == 2 else p
def pb(y, a, b, n=2000):
    rng = np.random.default_rng(0); d = []; N = len(y)
    while len(d) < n:
        i = rng.integers(0, N, N)
        if y[i].min() == y[i].max(): continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return roc_auc_score(y, a) - roc_auc_score(y, b), *np.percentile(d, [2.5, 97.5])
md = []
for task in ["primary", "breast", "breastF"]:
    R, D, y = load(task); md.append(f"\n### Task `{task}` (K={R['_K']}, n={R['_n']}, test pos rate {y.mean():.2f})\n\n| arm | val AUC | test AUC | 95% CI | test bal_acc |\n|---|---|---|---|---|")
    for a in ARMS:
        r = R[a]; ci = r["test_primary_ci95"]; md.append(f"| {a} | {r['val_primary']:.3f} | {r['test']['primary']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {r['test']['bal_acc']:.3f} |")
    P = {a: P1(D[a]) for a in ARMS}; bb = max(["beta_lr", "beta_mlp"], key=lambda a: roc_auc_score(y, P[a]))
    md.append(f"\nPaired bootstrap on test AUC (best beta-only = {bb}):\n\n| contrast | delta | 95% CI |\n|---|---|---|")
    ok = True
    for nm, o in [(f"set_func - {bb}", bb), ("set_func - set_perm", "set_perm"), ("set_func - set_idemb", "set_idemb"), ("set_func - set_cpgpt", "set_cpgpt")]:
        d, lo, hi = pb(y, P["set_func"], P[o]); md.append(f"| {nm} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        if o != "set_cpgpt": ok &= (d >= 0.02 and lo > 0)
    md.append(f"\nRule 'representation helps': {'YES' if ok else 'NO'}")
Path(O / "tables.md").write_text("\n".join(md)); print("\n".join(md))
