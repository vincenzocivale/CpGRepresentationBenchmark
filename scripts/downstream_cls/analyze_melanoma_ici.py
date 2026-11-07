import json, numpy as np, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
O = Path(__file__).resolve().parents[2] / "outputs/downstream_cls/melanoma_ici"
ARMS = ["beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"]; C = ["FFM", "B", "WUE"]
def load(K, tc, arm):
    d = O / f"K{K}" / tc / ("beta" if arm.startswith("beta") else "set")
    return np.load(d / f"proba_{arm}_seed0.npy")[:, 1], np.load(d / "y_test.npy"), json.load(open(d / "results_seed0.json"))["arms"][arm]
out = []
for K in (20000, 5000):
    P, Y, F, V = {}, np.concatenate([load(K, c, "beta_lr")[1] for c in C]), {}, {}
    fold = np.concatenate([[i] * len(load(K, c, "beta_lr")[1]) for i, c in enumerate(C)])
    out.append(f"\n### K={K}\n\n| arm | val AUC (FFM/B/WUE test folds) | test AUC FFM | B | WUE | pooled AUC [95% CI] | pooled bal_acc |\n|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(0); B = [rng.integers(0, len(Y), len(Y)) for _ in range(2000)]
    B = [i for i in B if len(set(Y[i])) == 2]
    for a in ARMS:
        r = [load(K, c, a) for c in C]; p = np.concatenate([x[0] for x in r]); P[a] = p
        auc = lambda i, p=p: roc_auc_score(Y[i], p[i])
        bs = [auc(i) for i in B]; ci = np.percentile(bs, [2.5, 97.5])
        ba = balanced_accuracy_score(Y, np.concatenate([(x[0] > .5) for x in r]))
        out.append(f"| {a} | " + '/'.join('%.2f' % x[2]["val_primary"] for x in r) + " | " + " | ".join('%.2f' % x[2]["test"]["auc"] for x in r) + f" | {roc_auc_score(Y,p):.3f} [{ci[0]:.2f},{ci[1]:.2f}] | {ba:.3f} |")
    best = max(["beta_lr", "beta_mlp"], key=lambda a: roc_auc_score(Y, P[a]))
    out.append("\nPaired bootstrap on pooled test AUC (set_func minus X), 2000 resamples of 61 pooled test predictions:\n\n| comparison | delta | 95% CI |\n|---|---|---|")
    for lab, o in [(f"best beta-only ({best})", best), ("set_perm", "set_perm"), ("set_idemb", "set_idemb"), ("set_cpgpt", "set_cpgpt")]:
        d = np.array([roc_auc_score(Y[i], P["set_func"][i]) - roc_auc_score(Y[i], P[o][i]) for i in B])
        out.append(f"| set_func - {lab} | {roc_auc_score(Y,P['set_func'])-roc_auc_score(Y,P[o]):+.3f} | [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}] |")
open(O / "analysis.md", "w").write("\n".join(out)); print("\n".join(out))
