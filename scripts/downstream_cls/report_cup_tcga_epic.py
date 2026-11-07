"""Paired-bootstrap comparisons + table for cup_tcga_epic. python -I report_cup_tcga_epic.py"""
import json, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from harness import metrics
D = Path("/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark/outputs/downstream_cls/cup_tcga_epic")
res, P = {}, {}
for d in ("K20000_beta", "K20000_set"):
    r = json.load(open(D / d / "results_seed0.json")); res.update(r["arms"])
    for a in r["arms"]: P[a] = np.load(D / d / f"proba_{a}_seed0.npy")
y = np.load(D / "K20000_beta/y_test.npy") if (D / "K20000_beta/y_test.npy").exists() else np.load(D / "K20000_set/y_test.npy")
arms = ["beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"]
L = ["| arm | val bal_acc | test bal_acc [95% CI] | macro_f1 | acc | AUC |", "|---|---|---|---|---|---|"]
for a in arms:
    t = res[a]["test"]; ci = res[a]["test_primary_ci95"]
    L.append(f"| {a} | {res[a]['val_primary']:.3f} | {t['bal_acc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {t['macro_f1']:.3f} | {t['acc']:.3f} | {t['auc']:.3f} |")
rng = np.random.default_rng(0); idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
f = lambda a, i: metrics(y[i], P[a][i])["primary"]
def paired(a, b):
    d = np.array([f(a, i) - f(b, i) for i in idx]); return f(a, np.arange(len(y))) - f(b, np.arange(len(y))), np.percentile(d, [2.5, 97.5])
best = max(["beta_lr", "beta_mlp"], key=lambda a: res[a]["test"]["primary"])
L += ["", f"Paired bootstrap (2000 resamples of test samples), delta in bal_acc:", "", "| comparison | delta | 95% CI |", "|---|---|---|"]
out = {}
for name, b in [(f"set_func - {best} (best beta-only)", best), ("set_func - set_perm", "set_perm"), ("set_func - set_idemb", "set_idemb"), ("set_func - set_cpgpt", "set_cpgpt")]:
    d, ci = paired("set_func", b); out[b] = (d, ci)
    L.append(f"| {name} | {d:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
ok = lambda b: out[b][0] >= 0.02 and out[b][1][0] > 0
helps = ok(best) and ok("set_perm") and ok("set_idemb")
L += ["", f"Rule 'representation helps': {helps}; rule 'func > cpgpt': {helps and ok('set_cpgpt')} (cpgpt criterion alone: {ok('set_cpgpt')})"]
(D / "results_table.md").write_text("\n".join(L)); print("\n".join(L))
