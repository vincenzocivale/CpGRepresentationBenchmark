#!/usr/bin/env python3
"""B4 Level 0: train MLP adapters on frozen NTv3-pre and write the hidden layer as CpG embeddings (b4_l0_<arm>.h5).

  python scripts/b4_level0.py --arms func perm shift seq rand
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from cpg_repr_benchmark.b4.genome import BIN, HELDOUT
from cpg_repr_benchmark.b4.level0 import build_adapter, circular_shift_rows, fast_auroc, permute_rows
from cpg_repr_benchmark.b4.seqfeat import N_MAPS, apply_channels, fit_channels

PRE = "data/cache/representations/ntv3_pre_latent_native.h5"
RAW = "data/cache/representations/regulatory_histone_dnase__raw2492.h5"
OUTD = Path("outputs/b4_training_objective/level0")
CACHE = Path("data/cache/representations")
DATA = Path("outputs/b4_training_objective/data")


def sha256(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(block):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["func", "perm", "shift", "seq", "rand"])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N rows only")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUTD.mkdir(parents=True, exist_ok=True)
    reg = pd.read_parquet("data/cpg/registries/array_cpg_map.parquet", columns=["cpg_idx", "chr", "pos"]).set_index("cpg_idx")
    with h5py.File(PRE) as h:
        cpg = h["cpg_idx"][:]
        if a.limit:
            sel = np.sort(np.random.default_rng(0).choice(len(cpg), a.limit, replace=False))
            X = h["embedding"][:][sel]
        else:
            sel = np.arange(len(cpg))
            X = h["embedding"][:]
    cpg = cpg[sel]
    chrom = reg.loc[cpg, "chr"].to_numpy()
    pos = reg.loc[cpg, "pos"].to_numpy()
    with h5py.File(RAW) as h:
        raw_pos = pd.Series(np.arange(h["cpg_idx"].shape[0]), index=h["cpg_idx"][:])
        order = raw_pos.loc[cpg].to_numpy()
        Yfull = h["embedding"][:]
    Yfull = Yfull[order]
    Y = (Yfull > 0).astype(np.uint8)
    del Yfull
    held = np.isin(chrom, HELDOUT)
    train = np.flatnonzero(~held)
    print(f"N={len(X)} train={len(train)} heldout(chr8/9)={held.sum()} K={Y.shape[1]} prevalence mean={Y[train].mean():.3f}", flush=True)
    tt = pd.read_csv(DATA / "track_table.csv")
    grp = tt.group[tt.raw2492_col >= 0].to_numpy()
    mu = X[train].astype(np.float32).mean(0)
    sd = X[train].astype(np.float32).std(0) + 1e-6
    results = {}
    for arm in a.arms:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        if arm in ("func", "rand"):
            T = Y
        elif arm == "perm":
            T = permute_rows(Y, train, a.seed + 1)
        elif arm == "shift":
            T = circular_shift_rows(Y, chrom, pos, a.seed + 2)
        elif arm == "seq":
            vals = np.empty((len(X), N_MAPS), np.float16)
            for c in np.unique(chrom):
                m = np.flatnonzero(chrom == c)
                sf = np.load(DATA / f"seqfeat_{c}.npy", mmap_mode="r")
                vals[m] = np.asarray(sf[:, (pos[m] - 1) // BIN]).T
            spec = fit_channels(vals[train], Y[train].mean(0), a.seed + 3)
            T = apply_channels(vals, spec)
            np.savez(OUTD / "l0_seq_spec.npz", **spec)
            print("seq channel prevalence achieved vs target: mean abs err", np.abs(spec["achieved"] - Y[train].mean(0)).mean(), flush=True)
        else:
            raise ValueError(arm)
        dev = a.device
        net = build_adapter(X.shape[1], Y.shape[1], a.hidden).to(dev)
        mu_t, sd_t = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)
        info = {"arm": arm, "train_loss_last": None}
        if arm != "rand":
            Xg = torch.tensor(X[train], device=dev)
            Tg = torch.tensor(T[train], device=dev)
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
            spe = -(-len(train) // a.batch)
            total = spe * a.epochs
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, spe=spe, total=total: min(1.0, (s + 1) / spe) * 0.5 * (1 + np.cos(np.pi * min(s / total, 1.0))))
            g = torch.Generator(device=dev).manual_seed(a.seed)
            losses = []
            for ep in range(a.epochs):
                perm = torch.randperm(len(train), device=dev, generator=g)
                for i in range(spe):
                    b = perm[i * a.batch : (i + 1) * a.batch]
                    x = (Xg[b].float() - mu_t) / sd_t
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), Tg[b].float())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                    losses.append(loss.item())
                if ep % 5 == 0 or ep == a.epochs - 1:
                    print(f"[{arm}] epoch {ep} loss {np.mean(losses[-spe:]):.5f}", flush=True)
            info["train_loss_last"] = float(np.mean(losses[-spe:]))
            del Xg, Tg
        # embeddings for all CpGs + held-out AUROC on TRUE raw2492 targets (chr8/9)
        net.eval()
        emb = np.empty((len(X), a.hidden), np.float16)
        hl = np.flatnonzero(held)
        logits_h = []
        with torch.no_grad():
            for i in range(0, len(X), 16384):
                x = (torch.tensor(X[i : i + 16384], device=dev).float() - mu_t) / sd_t
                hdn = net.hidden_rep(x)
                emb[i : i + 16384] = hdn.cpu().numpy().astype(np.float16)
            for i in range(0, len(hl), 16384):
                x = (torch.tensor(X[hl[i : i + 16384]], device=dev).float() - mu_t) / sd_t
                logits_h.append(net(x).cpu().numpy())
        assert np.isfinite(emb.astype(np.float32)).all() and np.abs(emb).max() < 6e4
        auc = fast_auroc(np.concatenate(logits_h), Y[hl])
        info["heldout_auroc_true_targets_mean"] = float(np.nanmean(auc))
        for gname in ("histone", "dnase"):
            info[f"heldout_auroc_{gname}"] = float(np.nanmean(auc[grp == gname]))
        out = CACHE / f"b4_l0_{arm}{a.tag}.h5"
        tmp = out.with_suffix(".tmp.h5")
        with h5py.File(tmp, "w") as h:
            h.create_dataset("cpg_idx", data=cpg.astype(np.int64))
            h.create_dataset("embedding", data=emb, chunks=(1024, a.hidden))
        tmp.replace(out)
        meta = {"representation": f"b4_l0_{arm}{a.tag}", "n_loci": len(X), "native_dim": a.hidden, "dtype": "float16",
                "source": "frozen ntv3_pre_latent_native -> MLP adapter hidden (post-GELU)", "seed": a.seed,
                "heldout_chromosomes_excluded_from_adapter_training": list(HELDOUT), "epochs": a.epochs, "batch": a.batch,
                "lr": a.lr, "wd": a.wd, "patient_specific": False, "supervision": f"b4_level0_{arm}",
                "created_utc": datetime.now(timezone.utc).isoformat(), "sha256": sha256(out), **info}
        out.with_suffix(".h5.json").write_text(json.dumps(meta, indent=2))
        results[arm] = meta
        print(json.dumps(info), flush=True)
    (OUTD / f"level0_summary{a.tag}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
