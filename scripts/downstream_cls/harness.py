"""Shared harness: does a CpG-locus representation help sample-level classification from methylation?

Every dataset agent prepares arrays and calls `run_all`; models/protocol are identical across datasets.

Arms (all on the SAME K selected CpGs, same splits, same tuning budget):
  beta_lr      L2 logistic regression on betas (standardized with train stats)
  beta_mlp     MLP on the K-dim beta vector
  set_idemb    set model, token = [free learned per-CpG ID embedding, beta]   (capacity control, no external info)
  set_perm     set model, frozen representation but rows SHUFFLED across CpGs (content control)
  set_func     set model, frozen functional-annotation SVD (first `dim` comps)
  set_cpgpt    set model, frozen CpGPT-large locus embedding (PCA128)
Primary question: set_func > set_perm/set_idemb/beta_*  (representation content helps) and set_func > set_cpgpt.

Set model (`SetClassifier`): per CpG c with frozen embedding e_c and train-standardized beta b_c
    z_c = phi(LayerNorm(e_c));   h_c = GELU( W (z_c * (1 + s*b_c)) + w*b_c )     (FiLM: beta modulates the locus code)
    patient vector = sum_c h_c / sqrt(K_c)  ->  MLP head.
Parameters do not depend on K or on which CpGs are present, so a trained model can be applied to any CpG subset/platform.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "data/cpg/registries/array_cpg_map.parquet"
STORES = {
    "func": ROOT / "data/cache/representations/functional_annotations__pca_native_genomewide.h5",   # SVD-256, ordered
    "cpgpt": ROOT / "data/cache/representations/b1b2/b2_cpgpt_large_locus_pca128.h5",              # PCA-128
}
DIM = 128


def chrpos_key(chrom, pos) -> np.ndarray:
    """processed-dataset cpg_idx convention: chrom_number*1e9 + pos (chrX=23, chrY=24)."""
    c = pd.Series(chrom).astype(str).str.replace("chr", "", regex=False).replace({"X": "23", "Y": "24"}).astype(int).to_numpy()
    return c.astype(np.int64) * 10**9 + np.asarray(pos, dtype=np.int64)


def load_embeddings(keys: np.ndarray) -> dict[str, np.ndarray | None]:
    """keys: processed-style cpg_idx (chrom*1e9+pos). Returns {name: (len(keys), DIM) float32} + 'covered' bool mask under key 'covered'."""
    reg = pd.read_parquet(REG, columns=["cpg_idx", "chr", "pos"])
    reg["key"] = chrpos_key(reg["chr"], reg["pos"])
    key2store = pd.Series(reg["cpg_idx"].to_numpy(), index=reg["key"].to_numpy())
    store_idx = key2store.reindex(keys).to_numpy()  # NaN if CpG absent from the 408k registry
    out, covered = {}, ~np.isnan(store_idx)
    for name, path in STORES.items():
        with h5py.File(path) as f:
            ids, emb = f["cpg_idx"][:], f["embedding"][:, :DIM].astype(np.float32)
            order = np.argsort(ids)
            q = np.nan_to_num(store_idx, nan=-1).astype(np.int64)
            pos = np.clip(np.searchsorted(ids[order], q), 0, len(ids) - 1)
            ok = covered & (ids[order][pos] == q)
            E = np.zeros((len(keys), DIM), np.float32)
            E[ok] = emb[order[pos[ok]]]
            out[name] = E
            covered &= ok
    out["covered"] = covered
    return out


def select_cpgs(Xtr, ytr, covered, k, how="var"):
    """train-only CpG selection among covered CpGs. Returns column indices."""
    cand = np.where(covered & np.isfinite(Xtr).mean(0).__gt__(0.9))[0]
    X = np.nan_to_num(Xtr[:, cand], nan=np.nanmean(Xtr))
    if how == "var":
        score = X.var(0)
    else:  # |t|-like score, multiclass via F
        m = X.mean(0); sw = np.zeros(X.shape[1]); sb = np.zeros(X.shape[1])
        for c in np.unique(ytr):
            Xc = X[ytr == c]; sb += len(Xc) * (Xc.mean(0) - m) ** 2; sw += ((Xc - Xc.mean(0)) ** 2).sum(0)
        score = sb / (sw + 1e-9)
    return cand[np.argsort(-score)[:k]]


def metrics(y, P):
    """P: (n, n_classes) probabilities. Primary = AUC (binary) / macro-balanced-acc (multiclass)."""
    n_cls = P.shape[1]; pred = P.argmax(1)
    r = {"bal_acc": float(balanced_accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")), "acc": float((pred == y).mean())}
    try:
        if n_cls == 2:
            r["auc"] = float(roc_auc_score(y, P[:, 1])); r["auprc"] = float(average_precision_score(y, P[:, 1]))
        else:
            present = np.unique(y)
            r["auc"] = float(roc_auc_score(y, P[:, present] / P[:, present].sum(1, keepdims=True), multi_class="ovr", labels=present, average="macro"))
    except ValueError:
        r["auc"] = float("nan")
    r["primary"] = r["auc"] if n_cls == 2 else r["bal_acc"]
    return r


def bootstrap_ci(y, P, n=500, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        v.append(metrics(y[i], P[i])["primary"])
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


class SetClassifier(nn.Module):
    def __init__(self, n_cls, H=128, emb_dim=DIM, n_cpg=None, free_id=False, drop=0.2):
        super().__init__()
        self.free_id = free_id
        if free_id:
            self.id_emb = nn.Embedding(n_cpg, emb_dim)  # trained from scratch; only works for the fixed CpG set
        self.ln = nn.LayerNorm(emb_dim)
        self.phi = nn.Sequential(nn.Linear(emb_dim, H), nn.GELU(), nn.Linear(H, H))
        self.s = nn.Parameter(torch.randn(H) * 0.1); self.w = nn.Parameter(torch.randn(H) * 0.1)
        self.tok = nn.Linear(H, H)
        self.head = nn.Sequential(nn.LayerNorm(H), nn.Dropout(drop), nn.Linear(H, H), nn.GELU(), nn.Dropout(drop), nn.Linear(H, n_cls))

    def forward(self, b, E, idx=None):
        """b: (B, k) standardized betas; E: (k, emb_dim) frozen embeddings (or None if free_id); idx: (k,) CpG ids for free_id."""
        z = self.phi(self.ln(self.id_emb(idx) if self.free_id else E))            # (k, H)
        h = torch.nn.functional.gelu(self.tok(z[None] * (1 + self.s * b[..., None])) + self.w * b[..., None])  # (B, k, H)
        return self.head(h.sum(1) / b.shape[1] ** 0.5)


def _standardize(Xtr, *others):
    mu = np.nanmean(Xtr, 0); sd = np.nanstd(Xtr, 0) + 1e-3
    f = lambda X: np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float32)
    return [f(Xtr)] + [f(o) for o in others]


def _fit_torch(model, mkfwd, Xtr, ytr, Xva, yva, n_cls, lr, wd, epochs, bs, sub, dev, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model.to(dev); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    cw = torch.tensor(len(ytr) / (n_cls * np.maximum(np.bincount(ytr, minlength=n_cls), 1)), dtype=torch.float32, device=dev)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train(); perm = rng.permutation(len(ytr))
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            cols = torch.tensor(np.sort(rng.choice(Xtr.shape[1], int(Xtr.shape[1] * sub), replace=False)), device=dev) if sub < 1 else None
            loss = nn.functional.cross_entropy(mkfwd(model, Xt[j].to(dev), cols), yt[j].to(dev), weight=cw, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); pv = _predict(model, mkfwd, Xva, dev)
        sc = metrics(yva, pv)["primary"]
        if sc > best + 1e-4: best, bad, best_state = sc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8: break
    model.load_state_dict(best_state); return model, best


@torch.no_grad()
def _predict(model, mkfwd, X, dev, bs=64):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(mkfwd(model, torch.tensor(X[i:i + bs]).to(dev), None).float(), -1).cpu().numpy())
    return np.concatenate(out)


def run_all(data: dict, out_dir: str | Path, seed: int = 0, K: int = 20000, select: str = "var", n_trials: int = 6,
            arms=("beta_lr", "beta_mlp", "set_idemb", "set_perm", "set_func", "set_cpgpt"), epochs: int = 60, dev="cuda"):
    """data: Xtr,ytr,Xva,yva,Xte,yte (betas n x L float32, NaN allowed; y int 0..C-1), keys (L,) chrom*1e9+pos, meta (dict).
    Val must come from the train cohort(s); test is touched once per arm after tuning on val. Writes <out_dir>/results_seed<seed>.json"""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    n_cls = int(max(ytr.max(), yva.max(), yte.max()) + 1)
    emb = load_embeddings(data["keys"])
    cols = select_cpgs(Xtr, ytr, emb["covered"], K, select)
    Etab = {"func": emb["func"][cols], "cpgpt": emb["cpgpt"][cols]}
    rng = np.random.default_rng(1234)
    Etab["perm"] = Etab["func"][rng.permutation(len(cols))]
    Etab["idemb"] = None
    Str, Sva, Ste = _standardize(Xtr[:, cols], Xva[:, cols], Xte[:, cols])
    res = {"meta": data.get("meta", {}), "K": len(cols), "select": select, "seed": seed, "n_classes": n_cls,
           "n": {"train": len(ytr), "val": len(yva), "test": len(yte)}, "arms": {}}
    sampler = np.random.default_rng(seed)
    grid = lambda: dict(lr=float(10 ** sampler.uniform(-4, -2.5)), wd=float(10 ** sampler.uniform(-3, -1)), H=int(sampler.choice([64, 128])),
                        drop=float(sampler.choice([0.2, 0.4])), sub=float(sampler.choice([0.3, 0.6, 1.0])))
    trials = [grid() for _ in range(n_trials)]  # same configs for every torch arm = same tuning budget
    for arm in arms:
        t0 = time.time(); best = None
        if arm == "beta_lr":
            for C in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1][:max(n_trials, 6)]:
                m = LogisticRegression(C=C, max_iter=300).fit(Str, ytr)
                s = metrics(yva, m.predict_proba(Sva))["primary"]
                if best is None or s > best[0]: best = (s, C, m)
            P = best[2].predict_proba(Ste); cfg = {"C": best[1]}
        else:
            for tr in trials:
                if arm == "beta_mlp":
                    model = nn.Sequential(nn.Dropout(0.2), nn.Linear(len(cols), tr["H"] * 4), nn.GELU(), nn.Dropout(tr["drop"]), nn.Linear(tr["H"] * 4, n_cls))
                    fwd = lambda m, x, c: m(x); sub = 1.0
                else:
                    E = {"set_func": "func", "set_cpgpt": "cpgpt", "set_perm": "perm", "set_idemb": "idemb"}[arm]
                    model = SetClassifier(n_cls, H=tr["H"], n_cpg=len(cols), free_id=(E == "idemb"), drop=tr["drop"])
                    Et = None if E == "idemb" else torch.tensor(Etab[E], device=dev)
                    ids = torch.arange(len(cols), device=dev)
                    def fwd(m, x, c, Et=Et, ids=ids):
                        if c is None: return m(x, Et, ids)
                        return m(x[:, c], None if Et is None else Et[c], ids[c])
                    sub = tr["sub"]
                model, v = _fit_torch(model, fwd, Str, ytr, Sva, yva, n_cls, tr["lr"], tr["wd"], epochs, 32, sub, dev, seed)
                if best is None or v > best[0]: best = (v, tr, model, fwd)
            P = _predict(best[2], best[3], Ste, dev); cfg = best[1]
            vbest = best[0]; del best; torch.cuda.empty_cache(); best = (vbest, cfg)
        res["arms"][arm] = {"val_primary": best[0], "cfg": cfg, "test": metrics(yte, P), "test_primary_ci95": bootstrap_ci(yte, P), "sec": time.time() - t0}
        np.save(out_dir / f"proba_{arm}_seed{seed}.npy", P)
        print(arm, res["arms"][arm]["test"], flush=True)
        (out_dir / f"results_seed{seed}.json").write_text(json.dumps(res, indent=1, default=str))
    np.save(out_dir / "y_test.npy", yte)
    return res
