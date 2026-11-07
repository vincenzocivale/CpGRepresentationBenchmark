#!/usr/bin/env python3
"""LEACE linear erasure of a track group from enformer_functional_native (5313 cols), then recovery probes + configs.

For each group, Z = scores of its top-K PCs (full-column Z would span the whole numerical rank-801 space and erase everything).
The eraser x' = mu + R (x - mu) makes cov(x', Z) = 0 exactly (all 5313 columns kept) (Belrose et al. 2023),
so no linear probe can recover Z from x'. Eraser is fit on a random 80% of CpGs (label-free, patient-independent);
probes are scored on the other 20%. Arms: histone_dnase, tf, rand2682 (same size as histone_dnase).

  python scripts/make_enformer_leace.py [--spectrum]   # --spectrum: only print eigen/singular spectra and exit
"""
import argparse, os, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_enformer_ablation import G, ARMS  # noqa: E402

SRC = ROOT / "data/cache/representations/enformer_functional_native.h5"
GROUPS = {"histone_dnase": G["histone_dnase"].values, "tf": G["tf"].values, "rand2682": ~ARMS["drop_rand2682"]}
EIG_TOL, SV_TOL = 1e-6, 1e-4  # relative cutoffs for pseudo-inverse / rank of the erased subspace
K = int(os.environ.get("LEACE_K", 20)); NPC, SEED = K + 40, 0  # LEACE_K / LEACE_GROUPS env select dose and arms; erase the top-K PCs of the group; probe PCs 1..K (erased) and K+1..NPC (not erased)
dev = "cuda"


def covariance(X, rows):
    d = X.shape[1]; s = torch.zeros(d, dtype=torch.float64, device=dev); ss = torch.zeros(d, d, dtype=torch.float64, device=dev)
    for i in range(0, len(rows), 20000):
        c = X[rows[i:i + 20000]].double(); s += c.sum(0); ss += c.T @ c
    n = len(rows); mu = s / n
    return mu, (ss - n * torch.outer(mu, mu)) / (n - 1)


def eraser(mu, S, C):
    lam, U = torch.linalg.eigh(S); ok = lam > EIG_TOL * lam.max()
    Wh = (U * torch.where(ok, lam.clamp_min(0).sqrt(), torch.zeros_like(lam))) @ U.T                    # Sigma^{1/2}
    Wi = (U * torch.where(ok, lam.clamp_min(1e-300).rsqrt(), torch.zeros_like(lam))) @ U.T              # Sigma^{-1/2}
    Um, s, _ = torch.linalg.svd(Wi @ C, full_matrices=False); r = int((s > SV_TOL * s[0]).sum())
    P = Um[:, :r] @ Um[:, :r].T
    return torch.eye(len(mu), dtype=torch.float64, device=dev) - Wh @ P @ Wi, r, int(ok.sum())


def apply(X, rows, R, mu, cols):
    out = torch.empty(len(rows), len(cols) if cols is not None else X.shape[1], device=dev)
    for i in range(0, len(rows), 20000):
        y = ((X[rows[i:i + 20000]].double() - mu) @ R.T + mu)
        out[i:i + 20000] = (y if cols is None else y[:, cols]).float()
    return out


def raw(X, rows, cols):
    return X[rows][:, cols].float()


def r2(pred, y):
    return float(1 - ((pred - y) ** 2).sum(0).div(((y - y.mean(0)) ** 2).sum(0)).mean())


def probe(Xtr, Ytr, Xte, Yte):
    m, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6); Xtr, Xte = (Xtr - m) / sd, (Xte - m) / sd
    X64 = Xtr.double(); A = X64.T @ X64 + 1e-3 * len(Xtr) * torch.eye(Xtr.shape[1], dtype=torch.float64, device=dev)
    lin = r2((Xte.double() @ torch.linalg.solve(A, X64.T @ Ytr.double())).float(), Yte)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, Ytr.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(6):
        for b in torch.randperm(len(Xtr), device=dev).split(2048):
            opt.zero_grad(); torch.nn.functional.mse_loss(net(Xtr[b]), Ytr[b]).backward(); opt.step()
    with torch.no_grad(): mlp = r2(net(Xte), Yte)
    return lin, mlp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spectrum", action="store_true"); a = ap.parse_args()
    with h5py.File(SRC) as f:
        idx = f["cpg_idx"][:]; X = torch.from_numpy(f["embedding"][:]).to(dev)  # float16 on GPU
    perm = torch.from_numpy(np.random.default_rng(SEED).permutation(len(idx))).to(dev)
    fit, te = perm[: int(0.8 * len(idx))], perm[int(0.8 * len(idx)):]
    mu, S = covariance(X, fit)
    probe_fit = fit[:200000]
    rows = []
    for g, m in ((g, m) for g, m in GROUPS.items() if g in os.environ.get("LEACE_GROUPS", ",".join(GROUPS)).split(",")):
        gi = torch.from_numpy(np.flatnonzero(m)).to(dev); keep = np.flatnonzero(~m); kt = torch.from_numpy(keep).to(dev)
        lam, V = torch.linalg.eigh(S[gi][:, gi]); V, lam = V[:, -NPC:].flip(1), lam[-NPC:].flip(0)  # PC1 first
        R, rank, n_eig = eraser(mu, S, S[:, gi] @ V[:, :K])
        print(f"{g}: group={len(gi)} top-{K} PCs explain {float(lam[:K].sum() / torch.trace(S[gi][:, gi])):.3f} of group var; erased rank={rank}; eig kept={n_eig}/{len(mu)}", flush=True)
        if a.spectrum: continue
        pcs = lambda rows_: ((X[rows_][:, gi].double() - mu[gi]) @ V / lam.sqrt()).float()
        # sanity: corr(x', top-K PC scores) ~ 0 on held-out CpGs
        Xe = apply(X, te[:80000], R, mu, None).half().float(); Z = pcs(te[:80000])[:, :K]
        Xe, Z = Xe.double(), Z.double(); sd0 = S.diag().sqrt()
        cc = (Xe - Xe.mean(0)).T @ (Z - Z.mean(0)) / ((len(Z) - 1) * sd0[:, None] * Z.std(0)[None])  # scaled by ORIGINAL col std
        print(f"  held-out max|corr(x', Z)| = {cc.abs().max():.4f} (original embedding: ~0.9+)", flush=True); assert cc.abs().max() < 0.1
        del Xe, Z
        Ytr, Yte = pcs(probe_fit), pcs(te)
        sl = {"erasedPCs": slice(0, K), "otherPCs": slice(K, NPC)}
        for name, f_ in (("coldrop", lambda r_: raw(X, r_, kt)), ("leace", lambda r_: apply(X, r_, R, mu, None).half().float())):
            Xa, Xb = f_(probe_fit), f_(te)
            for tn, t in sl.items():
                lin, mlp = probe(Xa, Ytr[:, t], Xb, Yte[:, t])
                print(f"  probe {name} -> {tn}: linear R2={lin:.3f}  MLP R2={mlp:.3f}", flush=True)
                rows.append(dict(group=g, method=name, target=tn, K=K, erased_rank=rank, linear_r2=lin, mlp_r2=mlp))
        out = ROOT / f"data/cache/representations/enformer_leace{K}_{g}.h5"
        with h5py.File(out, "w") as o:
            o["cpg_idx"] = idx; d = o.create_dataset("embedding", (len(idx), len(mu)), dtype="f2")
            allrows = torch.arange(len(idx), device=dev)
            for i in range(0, len(idx), 100000): d[i:i + 100000] = apply(X, allrows[i:i + 100000], R, mu, None).half().cpu().numpy()
            o.attrs["erased_rank"] = rank; o.attrs["K"] = K
        for seed in (42,):
            c = yaml.safe_load((ROOT / f"configs/experiments/masking/enformer_functional__seed{seed}.yaml").read_text())
            r = c["representation"]; r["name"] = f"enformer_leace{K}_{g}"; r["store_h5"] = str(out.relative_to(ROOT))
            r["provenance"]["dim"] = len(mu); r["provenance"]["role"] = "ablation"
            r["source"] = f"enformer_functional_native, LEACE-erased top-{K} PCs of {g} ({len(gi)} tracks); all 5313 columns kept"
            c["experiment"]["name"] = f"enformer_leace{K}_{g}_s{seed}_m50"; c["experiment"]["output_root"] = "outputs/enformer_ablation/benchmark"
            p = ROOT / f"configs/experiments/enformer_ablation/leace{K}_{g}__seed{seed}.yaml"; p.write_text(yaml.safe_dump(c, sort_keys=False))
        print("  wrote", out.name, flush=True)
    if rows:
        p = ROOT / f"outputs/enformer_ablation/probe_recovery_K{K}.csv"; p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(p, index=False); print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
