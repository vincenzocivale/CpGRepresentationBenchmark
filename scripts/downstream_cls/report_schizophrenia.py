"""Aggregate per-fold results + paired bootstrap on test (AUC) -> outputs/downstream_cls/schizophrenia/REPORT_tables.md"""
import json, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
R = Path(__file__).resolve().parents[2] / "outputs/downstream_cls/schizophrenia"
ARMS = ["beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"]
out, deltas_all = [], {}
rng = np.random.default_rng(0)
def paired(y, a, b, B=2000):
    d, n = [], len(y)
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2: continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d); return roc_auc_score(y, a) - roc_auc_score(y, b), *np.percentile(d, [2.5, 97.5])
for fd in sorted(R.glob("test_*_K20000")):
    res, P = {}, {}
    for t in ("beta", "set"):
        j = fd / t / "results_seed0.json"
        if j.exists():
            res.update(json.load(open(j))["arms"])
            for a in json.load(open(j))["arms"]: P[a] = np.load(fd / t / f"proba_{a}_seed0.npy")[:, 1]
    if len(res) < 6: continue
    y = np.load(fd / "set" / "y_test.npy"); name = fd.name.split("_")[1]
    out.append(f"\n### Test cohort {name} (n={len(y)}, pos={int(y.sum())})\n\n| arm | val AUC | test AUC | 95% CI | test bal_acc |\n|---|---|---|---|---|")
    for a in ARMS:
        r = res[a]; ci = r["test_primary_ci95"]
        out.append(f"| {a} | {r['val_primary']:.3f} | {r['test']['primary']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {r['test']['bal_acc']:.3f} |")
    bb = max(["beta_lr", "beta_mlp"], key=lambda a: res[a]["test"]["primary"])
    out.append(f"\nPaired bootstrap (test AUC, 2000 resamples); best beta-only = {bb}\n\n| contrast | delta | 95% CI |\n|---|---|---|")
    for lab, other in [(f"set_func - {bb}", bb), ("set_func - set_perm", "set_perm"), ("set_func - set_idemb", "set_idemb"), ("set_func - set_cpgpt", "set_cpgpt")]:
        d, lo, hi = paired(y, P["set_func"], P[other]); out.append(f"| {lab} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"); deltas_all.setdefault(lab.split(" - ")[1] if "beta" not in lab else "best_beta", []).append(d)
    deltas_all.setdefault("_auc", {})[name] = {a: res[a]["test"]["primary"] for a in ARMS}
if "_auc" in deltas_all:
    A = deltas_all.pop("_auc"); out.append("\n### Mean test AUC over folds\n\n| arm | " + " | ".join(A) + " | mean |\n|---|" + "---|" * (len(A) + 1))
    for a in ARMS: out.append(f"| {a} | " + " | ".join(f"{A[f][a]:.3f}" for f in A) + f" | {np.mean([A[f][a] for f in A]):.3f} |")
    out.append("\nMean paired delta (set_func minus ...): " + ", ".join(f"{k}: {np.mean(v):+.3f}" for k, v in deltas_all.items()))
(R / "REPORT_tables.md").write_text("\n".join(out)); print("\n".join(out))
