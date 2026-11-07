#!/usr/bin/env python3
"""B4 Level 1: continue training NTv3-pre (MLM) with optional auxiliary peak-occupancy targets. One run = one (arm, backbone seed).

  python scripts/b4_train_backbone.py --arm B --seed 101 --out outputs/b4_training_objective/backbones/B_s101
  python scripts/b4_train_backbone.py --calibrate --seed 101     # writes lambda.json (loss-gradient matching, no downstream metric)
Data (windows, masks) depend ONLY on the seed; arms differ only in the target loss. Held-out chromosomes (chr8, chr9) get zero target loss.
"""
from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pyfaidx import Fasta
from torch import nn

from cpg_repr_benchmark.b4.genome import BIN, HELDOUT, Raster, draw_shifts
from cpg_repr_benchmark.b4.level1 import (
    TargetSource,
    fit_seq_spec,
    mlm_mask,
    parse_arm,
    sample_windows,
    select_tracks,
)
from cpg_repr_benchmark.representations.ntv3_post import TOK_N, fetch_tokens

FASTA = os.environ.get("B4_FASTA", "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta")
DATA = "outputs/b4_training_objective/data"
ROOT = Path("outputs/b4_training_objective")
CK = "InstaDeepAI/NTv3_650M_pre"


def load_backbone(device="cuda", remat=False):
    from huggingface_hub import snapshot_download
    code = Path(snapshot_download("InstaDeepAI/ntv3_base_model", allow_patterns=["*.py"]))
    sys.path.insert(0, str(code))
    import configuration_ntv3_pretrained as C
    import modeling_ntv3_pretrained as M
    cfg = C.Ntv3PreTrainedConfig.from_pretrained(CK)
    cfg.deconv_layers_to_save = (7,)
    for k in ["stem", "down_convolution", "up_convolution", "transformer_qkvo", "transformer_ffn", "modulation"]:
        if hasattr(cfg, k + "_compute_dtype"):
            setattr(cfg, k + "_compute_dtype", "bfloat16")
    if remat:
        cfg.use_remat_in_convs = True
        cfg.use_remat_in_transformer = True
    return M.NTv3PreTrained.from_pretrained(CK, config=cfg).to(device)


class Head(nn.Module):
    def __init__(self, k, prev, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 999)
        self.ln = nn.LayerNorm(1536)
        self.fc = nn.Linear(1536, max(k, 1))
        with torch.no_grad():
            self.fc.weight.copy_(torch.randn(self.fc.weight.shape, generator=g) * 0.02)
            if k:
                p = torch.tensor(np.clip(prev, 1e-4, 1 - 1e-4), dtype=torch.float32)
                self.fc.bias.copy_(torch.log(p / (1 - p)))
            else:
                self.fc.bias.zero_()

    def forward(self, e):  # e [B, L, C] -> [B, L/BIN, K]
        b, l, c = e.shape
        return self.fc(self.ln(e.float().reshape(b, l // BIN, BIN, c).mean(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="B")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--window", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--remat", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    tt = pd.read_csv(f"{DATA}/track_table.csv")
    fl = pd.read_csv(ROOT / "track_flags.csv").drop_duplicates("encode_accession").set_index("encode_accession").excl_cancer
    flags = pd.DataFrame({"excl_cancer": tt.accession.map(fl).fillna(False).astype(bool)})
    spec = parse_arm("B" if a.calibrate else a.arm)
    cols = select_tracks(tt, spec, flags=flags, seed=a.seed) if spec.mode != "none" else select_tracks(tt, parse_arm("B"), seed=a.seed)
    cb = pd.read_csv(f"{DATA}/chrom_bins.csv").set_index("chrom").n_bins.to_dict()
    tr = [c for c in cb if c not in HELDOUT]
    cnt = sum(np.load(f"{DATA}/prevalence_count_{c}.npy") for c in tr) / sum(cb[c] for c in tr)
    prev = cnt[cols]
    ts = TargetSource(spec.mode if spec.mode != "none" else "true", Raster(DATA), cols, DATA)
    if spec.mode == "shift":
        ts.shifts = {c: s for c, s in draw_shifts(len(tt), cb, seed=a.seed + 7).items()}
    if spec.mode == "seq":
        ts.seq_spec = fit_seq_spec(DATA, prev, a.seed + 3)
    fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
    lengths = {c: len(fa[c]) for c in cb}
    n_win = a.steps * a.accum if not a.calibrate else 20
    def ok(c, s0):
        t, _ = fetch_tokens(fa, c, s0, a.window)
        return (t == TOK_N).mean() <= 0.25

    wins = sample_windows(a.seed, n_win, lengths, a.window, accept=ok)
    rng = np.random.default_rng(a.seed + 1)
    model = load_backbone(dev, a.remat)
    model.train()
    head = Head(len(cols), prev, a.seed).to(dev)
    params = [{"params": [p for p in model.parameters()], "lr": a.lr}, {"params": head.parameters(), "lr": a.lr * 10}]
    opt = torch.optim.AdamW(params, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.05 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(s / a.steps, 1.0)))))

    def micro(i, lam):
        c, s = wins[i]
        tok, _ = fetch_tokens(fa, c, s, a.window)
        inp, lab = mlm_mask(tok, rng)
        x = torch.from_numpy(inp.astype(np.int64))[None].to(dev)
        y = torch.from_numpy(lab.astype(np.int64))[None].to(dev)
        o = model.core(input_ids=x)
        mlm = F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].shape[-1]), y.reshape(-1), ignore_index=-100)
        use = lam is not None and lam > 0 and c not in HELDOUT
        fl = torch.zeros((), device=dev)
        if use:
            t = torch.from_numpy(ts.read(c, s // BIN, a.window // BIN)).to(dev).float()
            fl = F.binary_cross_entropy_with_logits(head(o["embeddings_deconv_7"].permute(0, 2, 1))[0], t)
        return mlm, fl, use

    def warm_head(n=200, lr=1e-3):
        """Head-only warm-up (backbone frozen), identical windows for every arm with targets; skipped for arm A."""
        ww = sample_windows(a.seed + 5, n, lengths, a.window, accept=ok)
        wr = np.random.default_rng(a.seed + 6)
        ho = torch.optim.Adam(head.parameters(), lr=lr)
        model.eval()
        for c, s0 in ww:
            if c in HELDOUT:
                continue
            tok, _ = fetch_tokens(fa, c, s0, a.window)
            inp, _ = mlm_mask(tok, wr)
            with torch.no_grad():
                e = model.core(input_ids=torch.from_numpy(inp.astype(np.int64))[None].to(dev))["embeddings_deconv_7"].permute(0, 2, 1)
            t = torch.from_numpy(ts.read(c, s0 // BIN, a.window // BIN)).to(dev).float()
            loss = F.binary_cross_entropy_with_logits(head(e)[0], t)
            ho.zero_grad(); loss.backward(); ho.step()
        model.train()
        print("head warm-up done, last loss", float(loss), flush=True)

    if a.calibrate or spec.mode != "none":
        warm_head()
    if a.calibrate:
        gm, gf = [], []
        ps = [p for p in model.parameters()]
        for i in range(20):
            if wins[i][0] in HELDOUT:
                continue
            mlm, fl, _ = micro(i, 1.0)
            for loss, store in ((mlm, gm), (fl, gf)):
                g = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
                store.append(float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None))))
        lam = float(np.mean(gm) / np.mean(gf))
        (ROOT / "lambda.json").write_text(json.dumps({"lambda": lam, "grad_norm_mlm": float(np.mean(gm)), "grad_norm_func": float(np.mean(gf)), "n": len(gm), "seed": a.seed}, indent=2))
        print("lambda", lam)
        return
    lam = a.lam if a.lam is not None else json.loads((ROOT / "lambda.json").read_text())["lambda"]
    lam = lam if spec.lam_on else 0.0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        sm = sf = 0.0
        nuse = 0
        for j in range(a.accum):
            mlm, fl, use = micro(step * a.accum + j, lam)
            (mlm / a.accum + (lam * fl / a.accum if use else 0.0)).backward()
            sm += mlm.item() / a.accum
            sf += fl.item()
            nuse += use
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        log.append({"step": step, "mlm": sm, "func": sf / max(nuse, 1), "n_func_windows": nuse, "grad_norm": float(gn)})
        if step % 20 == 0 or step == a.steps - 1:
            print(json.dumps(log[-1]), f"elapsed {time.time()-t0:.0f}s", flush=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "backbone.pt")
    json.dump({"args": vars(a), "lambda": lam, "n_tracks": len(cols), "log": log, "seconds": time.time() - t0}, open(out / "train_log.json", "w"))
    (out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
