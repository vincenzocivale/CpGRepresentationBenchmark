"""Aggregate hybrid_multi: per task, per arm mean±sd test AUC over seeds; delta vs lin_free (and with/without-embedding val selection);
bootstrap over TEST samples of the seed-averaged delta. Output: outputs/downstream_cls/hybrid_multi/REPORT.md"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent)); import harness
OUT = harness.ROOT / "outputs/downstream_cls/hybrid_multi"
HYB = ["hyb_func", "hyb_cpgpt", "hyb_perm"]; lines = ["# Hybrid (free linear + embedding-generated weights), multi-seed\n"]
for tdir in sorted(p for p in OUT.iterdir() if p.is_dir()):
    seeds = sorted(d for d in tdir.glob("seed*") if (d / f"results_{d.name.replace('seed','seed')}.json").exists())
    if not seeds: continue
    R, P = [], []
    for d in seeds:
        R.append(json.loads((d / f"results_{d.name}.json").read_text())); P.append({a: np.load(d / f"proba_{a}_{d.name}.npy")[:, 1] for a in R[-1]["arms"]})
    y = np.load(seeds[0] / "y_test.npy"); n = len(seeds)
    arms = ["lin_free"] + HYB
    # selection variants: pick (embedding vs none) by val score (= -val logloss), per seed
    for h in HYB:
        for r, p in zip(R, P):
            p[h + "_sel"] = p[h] if r["arms"][h]["val_primary"] > r["arms"]["lin_free"]["val_primary"] else p["lin_free"]
    arms += [h + "_sel" for h in HYB]
    auc = {a: np.array([roc_auc_score(y, p[a]) for p in P]) for a in arms}
    lines += [f"## {tdir.name} ({n} seeds, test n={len(y)})\n", "| arm | test AUC mean ± sd | per-seed |", "|---|---|---|"]
    for a in arms: lines.append(f"| {a} | {auc[a].mean():.3f} ± {auc[a].std():.3f} | {' '.join(f'{v:.3f}' for v in auc[a])} |")
    rng = np.random.default_rng(0); idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(500)) if len(np.unique(y[i])) == 2]
    lines += ["", "Seed-averaged delta in AUC (bootstrap over test samples):", "", "| comparison | delta | 95% CI | seeds with delta>0 |", "|---|---|---|---|"]
    comps = [(a, "lin_free") for a in HYB + [h + "_sel" for h in HYB]] + [("hyb_func", "hyb_perm"), ("hyb_func", "hyb_cpgpt")]
    for a, b in comps:
        d0 = (auc[a] - auc[b]).mean()
        bs = [np.mean([roc_auc_score(y[i], p[a][i]) - roc_auc_score(y[i], p[b][i]) for p in P]) for i in idx[:200]]
        lines.append(f"| {a} − {b} | {d0:+.3f} | [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] | {(auc[a]>auc[b]).sum()}/{n} |")
    lines.append("")
(OUT / "REPORT.md").write_text("\n".join(lines)); print("\n".join(lines))
