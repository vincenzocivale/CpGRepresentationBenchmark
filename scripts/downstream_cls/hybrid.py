"""Hybrid linear model: per-CpG free weights + a weight generated from the CpG representation.

    logits_k = sum_c ( W[c,k] + G(e_c)[k] ) * b_c + bias_k          b_c = train-standardized beta
    G = MLP(LayerNorm(e_c)) -> n_classes, last layer zero-initialised  => starts exactly as a free linear model.

Arms (same K CpGs, same splits, same tuning draws, same optimiser):
  lin_free    G disabled (= L2 linear softmax regression, trained with the same torch loop)
  hyb_func / hyb_cpgpt   G fed with functional-SVD128 / CpGPT-PCA128
  hyb_perm    G fed with the functional embedding shuffled across CpGs (content control)
The embedding can only help through G; with lambda_g -> large it reduces to lin_free, so any gain is attributable to e_c.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import harness as H


class HybridLinear(nn.Module):
    def __init__(self, K, n_cls, emb_dim=H.DIM, use_g=True, hid=64):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(K, n_cls)); self.b = nn.Parameter(torch.zeros(n_cls))
        self.use_g = use_g
        if use_g:
            self.ln = nn.LayerNorm(emb_dim)
            self.g = nn.Sequential(nn.Linear(emb_dim, hid), nn.GELU(), nn.Linear(hid, n_cls))
            nn.init.zeros_(self.g[-1].weight); nn.init.zeros_(self.g[-1].bias)

    def weights(self, E):
        return self.W + self.g(self.ln(E)) if self.use_g else self.W

    def forward(self, X, E):
        return X @ self.weights(E) + self.b


def fit(Xtr, ytr, Xva, yva, E, n_cls, use_g, hp, dev, seed, steps=400):
    torch.manual_seed(seed)
    m = HybridLinear(Xtr.shape[1], n_cls, use_g=use_g).to(dev)
    gp = list(m.g.parameters()) + list(m.ln.parameters()) if use_g else []
    opt = torch.optim.Adam([{"params": [m.W, m.b]}, {"params": gp}], lr=hp["lr"]) if use_g else torch.optim.Adam([m.W, m.b], lr=hp["lr"])
    Xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(ytr, device=dev)
    Xv = torch.tensor(Xva, device=dev)
    cw = torch.tensor(len(ytr) / (n_cls * np.maximum(np.bincount(ytr, minlength=n_cls), 1)), dtype=torch.float32, device=dev)
    best, state, bad = -1e9, None, 0
    for s in range(steps):
        m.train(); opt.zero_grad()
        loss = nn.functional.cross_entropy(m(Xt, E), yt, weight=cw) + hp["lw"] * (m.W ** 2).sum()
        if use_g: loss = loss + hp["lg"] * sum((p ** 2).sum() for p in m.g.parameters())
        loss.backward(); opt.step()
        if s % 10 == 9:
            with torch.no_grad(): pv = torch.softmax(m(Xv, E), -1).cpu().numpy()
            sc = -float(-np.log(np.clip(pv[np.arange(len(yva)), yva], 1e-9, 1)).mean())  # selection by val log-loss (no ties when val saturates)
            if sc > best + 1e-5: best, bad, state = sc, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 8: break
    m.load_state_dict(state); return m, best


def run_hybrid(data, out_dir, seed=0, K=20000, select="var", n_trials=12, arms=("lin_free", "hyb_func", "hyb_cpgpt", "hyb_perm"), dev="cuda"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    n_cls = int(max(ytr.max(), yva.max(), yte.max()) + 1)
    emb = H.load_embeddings(data["keys"]); cols = H.select_cpgs(Xtr, ytr, emb["covered"], K, select)
    Etab = {"func": emb["func"][cols], "cpgpt": emb["cpgpt"][cols]}
    Etab["perm"] = Etab["func"][np.random.default_rng(1234).permutation(len(cols))]
    Str, Sva, Ste = H._standardize(Xtr[:, cols], Xva[:, cols], Xte[:, cols])
    rng = np.random.default_rng(seed)
    trials = [dict(lr=float(10 ** rng.uniform(-3, -1.5)), lw=float(10 ** rng.uniform(-6.5, -2.5)), lg=float(10 ** rng.uniform(-6, -1))) for _ in range(n_trials)]
    res = {"K": len(cols), "seed": seed, "n": {"train": len(ytr), "val": len(yva), "test": len(yte)}, "n_classes": n_cls, "meta": data.get("meta", {}), "arms": {}}
    for arm in arms:
        use_g = arm != "lin_free"; key = {"hyb_func": "func", "hyb_cpgpt": "cpgpt", "hyb_perm": "perm"}.get(arm)
        E = torch.tensor(Etab[key], device=dev) if use_g else None
        best = None
        for hp in trials:
            m, v = fit(Str, ytr, Sva, yva, E, n_cls, use_g, hp, dev, seed)
            if best is None or v > best[0]: best = (v, hp, m)
        with torch.no_grad(): P = torch.softmax(best[2](torch.tensor(Ste, device=dev), E), -1).cpu().numpy()
        res["arms"][arm] = {"val_primary": best[0], "cfg": best[1], "test": H.metrics(yte, P), "test_primary_ci95": H.bootstrap_ci(yte, P)}
        np.save(out_dir / f"proba_{arm}_seed{seed}.npy", P); print(arm, res["arms"][arm]["test"], flush=True)
        del best; torch.cuda.empty_cache()
    np.save(out_dir / "y_test.npy", yte)
    (out_dir / f"results_seed{seed}.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def subsample_per_class(X, y, n, seed):
    rng = np.random.default_rng(seed); idx = []
    for c in np.unique(y):
        ic = np.where(y == c)[0]; idx += list(rng.choice(ic, min(n, len(ic)), replace=False))
    idx = np.sort(np.array(idx)); return X[idx], y[idx]
