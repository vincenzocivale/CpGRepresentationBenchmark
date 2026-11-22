#!/usr/bin/env python3
"""R17 probe: NTv3-pre intermediate-layer locus embeddings for a window-sampled subset of CpGs (not a full store).

Same windows and locus definition as ntv3_pre_latent_native (greedy 65,536-bp packing of all registry CpGs, centre region read;
representations/ntv3_post.py). Then --n-windows windows are drawn at random, proportional to windows per chromosome (seed --seed),
and every CpG of a drawn window is kept: each CpG has the same inclusion probability (uniform cluster sample, ~8.6 CpGs per window).
Layers (--layers): tfK = output of transformer block K (K=0: input to block 1) at the 128-bp token containing the CpG;
dcK (K=1..7) = output of deconv block K incl. skip at its resolution (128>>K bp; dc7 = final 1-bp embedding = the existing store, used as a check).
One h5: cpg_idx, chromosome, coordinate, layer_<name> (float16 [n,1536]), window_done (resumable: rerun the same command).
  python scripts/build_ntv3_layer_embeddings.py --out data/cache/representations/ntv3_pre_layers/ntv3_pre_layers.h5 \
      [--dtype fp16|fp32] [--n-windows 6000] [--limit-windows 3] [--check-store data/cache/representations/ntv3_pre_latent_native.h5]
  R48: --layers all --check-layers <R17 store> = all 20 layer outputs; shared layers asserted equal to the R17 store
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark.representations import ntv3_post as N  # noqa: E402

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
DEFAULT_LAYERS = "tf0,tf2,tf4,tf6,tf8,tf10,tf12,dc4,dc7"
# every layer output of NTv3-pre (all 1536-d): tf0 = transformer input, tf1..tf12 = transformer blocks, dc1..dc7 = deconv blocks (dc7 = final 1-bp embedding)
ALL_LAYERS = ",".join([f"tf{k}" for k in range(13)] + [f"dc{k}" for k in range(1, 8)])


def select_windows(chrom, plan, n_windows, seed):
    """Window indices drawn at random, proportional to windows per chromosome (at least 1 each)."""
    wc = np.array([chrom[a] for a, _, _ in plan]); rng = np.random.default_rng(seed); keep = []
    for c in sorted(set(wc)):
        idx = np.flatnonzero(wc == c)
        keep += rng.choice(idx, min(len(idx), max(1, round(n_windows * len(idx) / len(plan)))), replace=False).tolist()
    return sorted(keep)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--fasta", default=FASTA)
    p.add_argument("--layers", default=DEFAULT_LAYERS, help="comma list, or 'all' (tf0..tf12,dc1..dc7)")
    p.add_argument("--check-layers", default=None, help="earlier layer store of the same selection (R17): every shared layer must reproduce it")
    p.add_argument("--n-windows", type=int, default=6000)
    p.add_argument("--limit-windows", type=int, default=None, help="smoke: keep only the first N selected windows")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--batch-windows", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check-store", default=None, help="existing ntv3_pre_latent_native.h5: compare dc7 with it")
    a = p.parse_args()
    layers = (ALL_LAYERS if a.layers == "all" else a.layers).split(",")
    spec = {}
    for l in layers:
        kind, k = l[:2], int(l[2:])
        assert kind in ("tf", "dc") and (0 <= k <= 12 if kind == "tf" else 1 <= k <= 7), l
        spec[l] = (kind, k, 128 if kind == "tf" else 128 >> k)

    t = N.prepare_table(pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"]))
    chrom, pos = t["chr"].to_numpy(), t["pos"].to_numpy(np.int64)
    plan = N.plan_windows(chrom, pos, N.WINDOW)
    sel = select_windows(chrom, plan, a.n_windows, a.seed)
    if a.limit_windows:
        sel = sel[:: max(1, len(sel) // a.limit_windows)][: a.limit_windows]
    rows = np.concatenate([np.arange(plan[w][0], plan[w][1]) for w in sel])  # rows of t, ascending
    n, nw = len(rows), len(sel)
    first = np.cumsum([0] + [plan[w][1] - plan[w][0] for w in sel])
    print(f"{len(plan)} windows in total, {nw} selected, {n} CpGs, layers {layers}, dtype {a.dtype}", flush=True)

    fn, info = N.load_model("pre", a.device)
    import torch
    core = fn.model.core
    core.config.embeddings_layers_to_save = tuple(sorted({k for kind, k, _ in spec.values() if kind == "tf" and k > 0}))
    core.config.deconv_layers_to_save = tuple(sorted({k for kind, k, _ in spec.values() if kind == "dc"}))
    if a.dtype == "fp16":  # the model forces autocast off (fp32 compute); on Turing (no bf16) run the compute in fp16 autocast instead
        M = sys.modules[type(fn.model).__module__]
        M._autocast_to = lambda device_type, dtype_str: torch.autocast(device_type=device_type, dtype=torch.float16)
    tf0 = {}
    if "tf0" in spec:
        core.transformer_blocks[0].register_forward_pre_hook(lambda m, args: tf0.__setitem__("x", args[0]))

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.h5")
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    with h5py.File(tmp, "a") as h:
        if "window_done" not in h:
            tt = t.iloc[rows]
            h.create_dataset("cpg_idx", data=tt.cpg_idx.to_numpy(np.int64))
            h.create_dataset("chromosome", data=tt["chr"].to_numpy().astype("S8"))
            h.create_dataset("coordinate", data=tt["pos"].to_numpy(np.int64))
            for l in layers:
                h.create_dataset(f"layer_{l}", shape=(n, N.LATENT_DIM), dtype="float16", chunks=(min(1024, n), N.LATENT_DIM))
            h.create_dataset("window_done", data=np.zeros(nw, np.uint8))
        done, ds = h["window_done"][:], {l: h[f"layer_{l}"] for l in layers}
        fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
        mg, bad, todo = N.margin(N.WINDOW), 0, [i for i in range(nw) if not done[i]]
        for b0 in range(0, len(todo), a.batch_windows):
            batch = todo[b0:b0 + a.batch_windows]; X, offs = [], []
            for i in batch:
                s, e, c0 = plan[sel[i]]; start = N.window_start(c0, N.WINDOW)
                tok, _ = N.fetch_tokens(fa, chrom[s], start, N.WINDOW); off = pos[s:e] - 1 - start
                assert off.min() >= mg and off.max() < N.WINDOW - mg, "window rule violated"
                base, nxt, prv = tok[off], tok[np.minimum(off + 1, N.WINDOW - 1)], tok[off - 1]
                bad += int((~(((base == N._C) & (nxt == N._G)) | ((base == N._G) & (prv == N._C)))).sum())
                X.append(tok); offs.append(off)
            with torch.no_grad():
                o = core(input_ids=torch.from_numpy(np.stack(X).astype(np.int64)).to(a.device))
                for l, (kind, k, res) in spec.items():
                    H = tf0["x"] if l == "tf0" else (o[f"embeddings_{k}"] if kind == "tf" else o[f"embeddings_deconv_{k}"].permute(0, 2, 1))
                    for j, i in enumerate(batch):
                        v = H[j, torch.as_tensor(offs[j] // res, device=H.device)].float()
                        if not torch.isfinite(v).all() or v.abs().max() > N.FP16_MAX:
                            raise FloatingPointError(f"non-finite or fp16-overflowing value in layer {l}, window {sel[i]}")
                        ds[l][first[i]:first[i + 1]] = v.cpu().numpy().astype(np.float16)
            for i in batch:
                h["window_done"][i] = 1
            if (b0 // a.batch_windows) % 50 == 0 or b0 + a.batch_windows >= len(todo):
                h.flush(); print(f"step {b0 + len(batch)}/{len(todo)} windows, motif_bad={bad}", flush=True)
        if bad / n > 0.05:
            raise RuntimeError(f"coordinate audit failed: {bad}/{n} CpG motif mismatches")
        h.attrs.update(dict(info, n_loci=n, n_windows=nw, n_windows_total=len(plan), layers=json.dumps(layers), seed=a.seed, dtype=a.dtype,
                            sampling="window-level, proportional to windows per chromosome, all CpGs of a drawn window",
                            window_rule="same as ntv3_pre_latent_native (greedy packing, 65,536 bp, centre 24,576 bp read)"))
        cid = h["cpg_idx"][:]
    if a.check_store and "dc7" in layers:
        with h5py.File(tmp) as h, h5py.File(a.check_store) as r:
            ref_ids = r["cpg_idx"][:]; o = np.argsort(ref_ids); ri = o[np.searchsorted(ref_ids[o], cid)]
            ri_s = np.argsort(ri); X = h["layer_dc7"][:].astype(np.float32)
            R = np.empty_like(X); R[ri_s] = r["embedding"][ri[ri_s]].astype(np.float32)
        cos = (X * R).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(R, axis=1))
        print(f"check dc7 vs {a.check_store}: min cosine {cos.min():.5f}, mean {cos.mean():.5f}, rel L2 err "
              f"{np.linalg.norm(X - R) / np.linalg.norm(R):.5f}", flush=True)
        assert cos.min() > 0.99, "dc7 does not reproduce the existing store"
    if a.check_layers:  # same seed/windows => the CpGs are a subset of the old store's (equal with --n-windows 6000, no --limit-windows)
        with h5py.File(tmp) as h, h5py.File(a.check_layers) as r:
            rid = r["cpg_idx"][:]; o = np.argsort(rid); ri = o[np.searchsorted(rid[o], cid)]
            assert (rid[ri] == cid).all(), "CpGs differ from the check store"
            ri_s = np.argsort(ri)
            for l in sorted(set(layers) & {k[6:] for k in r if k.startswith("layer_")}):
                X = h[f"layer_{l}"][:].astype(np.float32); R = np.empty_like(X); R[ri_s] = r[f"layer_{l}"][ri[ri_s]].astype(np.float32)
                cos = (X * R).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(R, axis=1)); rel = np.linalg.norm(X - R) / np.linalg.norm(R)
                print(f"check {l} vs {a.check_layers}: min cosine {cos.min():.6f}, rel L2 err {rel:.6f}", flush=True)
                assert cos.min() > 0.999 and rel < 5e-3, f"layer {l} does not reproduce the old store"
    tmp.replace(out)
    print("done", out, f"(peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)


if __name__ == "__main__":
    main()
