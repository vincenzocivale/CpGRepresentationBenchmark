"""Paired-bootstrap comparison on the test set for the sarcoma run; prints markdown tables."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from harness import metrics
O = Path(__file__).resolve().parents[2] / "outputs/downstream_cls/sarcoma_GSE140686"
res, P = {}, {}
for d in ("K20000_beta", "K20000_set"):
    r = json.load(open(O / d / "results_seed0.json")); res.update(r["arms"])
    for a in r["arms"]: P[a] = np.load(O / d / f"proba_{a}_seed0.npy")
y = np.load(O / "K20000_set/y_test.npy"); assert (y == np.load(O / "K20000_beta/y_test.npy")).all()
print("| arm | val bal_acc | test bal_acc [95% CI] | test acc | K |\n|---|---|---|---|---|")
for a in ("beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"):
    t = res[a]["test"]; ci = res[a]["test_primary_ci95"]
    print(f"| {a} | {res[a]['val_primary']:.3f} | {t['primary']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {t['acc']:.3f} | 20000 |")
rng = np.random.default_rng(0); B = 2000; idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
bal = lambda a, i: metrics(y[i], P[a][i])["bal_acc"]
S = {a: np.array([bal(a, i) for i in idx]) for a in P}
best = max(("beta_lr", "beta_mlp"), key=lambda a: res[a]["test"]["primary"])
print(f"\nbest beta-only (by test, conservative): {best}\n\n| comparison | delta | 95% CI | pass (d>=0.02 & CI>0) |\n|---|---|---|---|")
for name, b in [(f"set_func - {best}", best), ("set_func - set_perm", "set_perm"), ("set_func - set_idemb", "set_idemb"), ("set_func - set_cpgpt", "set_cpgpt")]:
    d0 = res["set_func"]["test"]["bal_acc"] - res[b]["test"]["bal_acc"]; dd = S["set_func"] - S[b]; lo, hi = np.percentile(dd, [2.5, 97.5])
    print(f"| {name} | {d0:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {d0 >= 0.02 and lo > 0} |")
