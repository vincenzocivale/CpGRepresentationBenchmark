#!/usr/bin/env python3
"""R58 item 7: NTv3-pre-2026 (v2_pre = InstaDeepAI/NTv3_pretrained) layer-by-layer embeddings for the CpGs of the 2025 layer sweep (R48).

Sibling of build_ntv3_layer_embeddings.py (v1, 64 kb windows). The CpG set is taken from the 2025 layer store (--cpg-from, 51,016 CpGs), packed into 1 Mb windows with the
v2 rules of build_ntv3_post_embedding.py (greedy packing, centre 393,216 bp read, >= 327,680 bp of context on each side), forward pass in bf16 autocast as in R55.
Layers (v2 trunk = U-Net, 7 down/up levels, 14 transformer blocks of width 2048, decoder blocks of different widths; one vector per CpG, native width, float16):
  tf0        residual stream entering transformer block 1 (128-bp tokens)
  tfK        K = 1..13: residual stream after block K (= input of block K+1)
  tf14       after block 14 and the final RMSNorm (= 'after_transformer_embedding', the input of the decoder)
  dcK        K = 1..7: output of decoder block K at 64 >> (K-1) bp per position (dc7 = the final 1-bp embedding = the v2_pre latent store, checked)
One h5: cpg_idx, chromosome, coordinate, layer_<name>, window_done (resumable: rerun the same command).
  python scripts/build_ntv3_v2_layer_embeddings.py --cpg-from data/cache/representations/ntv3_pre_layers/ntv3_pre_layers_all.h5 \
      --out data/cache/representations/ntv3_v2_pre_layers/ntv3_v2_pre_layers_all.h5 --check-store data/cache/representations/ntv3_v2_pre_latent_1mb.h5 [--limit-windows 3] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark.representations import ntv3_post as N  # noqa: E402

FASTA_V2 = "data/external/reference/hg38.fa"
N_TF, N_DC = 14, 7
LAYERS = [f"tf{k}" for k in range(N_TF + 1)] + [f"dc{k}" for k in range(1, N_DC + 1)]


def res_of(name: str) -> int:
    """bp per position of a layer output."""
    return 128 if name.startswith("tf") else 64 >> (int(name[2:]) - 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--cpg-from", required=True, help="h5 with cpg_idx: the CpGs to extract (the 2025 layer store)")
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--fasta", default=FASTA_V2)
    p.add_argument("--layers", default="all", help="comma list or 'all'")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--limit-windows", type=int, default=None, help="smoke: only the first N windows")
    p.add_argument("--check-store", default=None, help="ntv3_v2_pre_latent_1mb.h5: dc7 must reproduce it (cosine) on the extracted CpGs")
    p.add_argument("--min-free-mib", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    layers = LAYERS if a.layers == "all" else a.layers.split(",")
    assert all(l in LAYERS for l in layers), layers

    with h5py.File(a.cpg_from) as h:
        want = h["cpg_idx"][:].astype(np.int64)
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    reg = reg[reg.cpg_idx.isin(want)]
    assert len(reg) == len(want), f"{len(want) - len(reg)} CpGs of {a.cpg_from} are not in the registry"
    t = N.prepare_table(reg)
    chrom, pos = t["chr"].to_numpy(), t["pos"].to_numpy(np.int64)
    plan = N.plan_windows(chrom, pos, N.V2_WINDOW)
    if a.limit_windows:
        plan = plan[: a.limit_windows]
    n = plan[-1][1]; nw = len(plan)
    print(json.dumps(dict(n_cpg_total=len(t), n_windows_total=len(N.plan_windows(chrom, pos, N.V2_WINDOW)), n_windows_run=nw, n_cpg_run=int(n), layers=len(layers), out=a.out)), flush=True)
    if a.dry_run:
        return
    if a.min_free_mib:
        N.wait_for_free_gpu(a.min_free_mib, log=lambda m: print(m, flush=True))
    import torch
    fn, info = N.load_model_v2("v2_pre", a.device, a.dtype)
    bb = fn.model.model  # trunk with mha_blocks / final_norm / decoder_blocks
    assert len(bb.mha_blocks) == N_TF and len(bb.decoder_blocks) == N_DC, (len(bb.mha_blocks), len(bb.decoder_blocks))
    cur = {"rows": None}   # per-window cytosine offsets (set before each forward)
    got: dict[str, np.ndarray] = {}

    def keep(name):
        def f(x):  # x: (1, L, C) channels-last; gather the CpG rows at this layer's resolution right away (no full-length copies kept)
            idx = torch.as_tensor(cur["rows"] // res_of(name), device=x.device)
            got[name] = x[0, idx].float().cpu().numpy()
        return f

    hooks = []
    for k in range(N_TF):
        if f"tf{k}" in layers:
            hooks.append(bb.mha_blocks[k].register_forward_pre_hook(lambda m, args, f=keep(f"tf{k}"): f(args[0])))
    if f"tf{N_TF}" in layers:
        hooks.append(bb.final_norm.register_forward_hook(lambda m, args, out, f=keep(f"tf{N_TF}"): f(out)))
    for k in range(1, N_DC + 1):
        if f"dc{k}" in layers:
            hooks.append(bb.decoder_blocks[k - 1].register_forward_hook(lambda m, args, out, f=keep(f"dc{k}"): f(out)))

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.h5")
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)  # v2_pre: uppercase 11-symbol alphabet
    mg, bad, t0 = N.margin(N.V2_WINDOW), 0, time.time()
    ac = dict(device_type=torch.device(a.device).type, dtype=getattr(torch, a.dtype), enabled=a.dtype != "float32")
    with h5py.File(tmp, "a") as h:
        if "window_done" not in h:
            tt = t.iloc[:n]
            h.create_dataset("cpg_idx", data=tt.cpg_idx.to_numpy(np.int64))
            h.create_dataset("chromosome", data=tt["chr"].to_numpy().astype("S8"))
            h.create_dataset("coordinate", data=tt["pos"].to_numpy(np.int64))
            h.create_dataset("window_done", data=np.zeros(nw, np.uint8))
        ds = {}
        done = h["window_done"][:]
        todo = [i for i in range(nw) if not done[i]]
        for i_t, i in enumerate(todo):
            s, e, c0 = plan[i]; start = N.window_start(c0, N.V2_WINDOW)
            tok, _ = N.fetch_tokens(fa, chrom[s], start, N.V2_WINDOW, fn.lut)
            off = pos[s:e] - 1 - start
            assert off.min() >= mg and off.max() < N.V2_WINDOW - mg, "window rule violated"
            base, nxt, prv = tok[off], tok[np.minimum(off + 1, N.V2_WINDOW - 1)], tok[off - 1]
            bad += int((~((np.isin(base, fn.c_ids) & np.isin(nxt, fn.g_ids)) | (np.isin(base, fn.g_ids) & np.isin(prv, fn.c_ids)))).sum())
            cur["rows"] = off; got.clear()
            with torch.no_grad(), torch.autocast(**ac):
                fn.model(input_ids=torch.from_numpy(tok[None].astype(np.int64)).to(a.device), skip_lm_head=True)
            for l in layers:
                v = got[l]
                if not np.isfinite(v).all() or np.abs(v).max() > N.FP16_MAX:
                    raise FloatingPointError(f"non-finite or fp16-overflowing value in layer {l}, window {i}")
                if l not in ds:
                    name = f"layer_{l}"
                    ds[l] = h[name] if name in h else h.create_dataset(name, shape=(n, v.shape[1]), dtype="float16", chunks=(min(1024, n), v.shape[1]))
                ds[l][s:e] = v.astype(np.float16)
            h["window_done"][i] = 1
            if i_t % 25 == 0 or i_t == len(todo) - 1:
                h.flush(); print(f"step {i_t + 1}/{len(todo)} windows, motif_bad={bad}, {time.time() - t0:.0f} s, gpu_peak {(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0:.1f} GB", flush=True)
        if bad / n > 0.05:
            raise RuntimeError(f"coordinate audit failed: {bad}/{n} CpG motif mismatches")
        h.attrs.update(dict(info, n_loci=int(n), n_windows=nw, layers=json.dumps(layers), dtype=a.dtype,
                            layer_definition="tf0 = input of block 1; tfK = after block K (K<14); tf14 = after final RMSNorm; dcK = output of decoder block K at 64>>(K-1) bp"))
        cid = h["cpg_idx"][:]
    for hk in hooks:
        hk.remove()
    if a.check_store and "dc7" in layers:
        with h5py.File(tmp) as h, h5py.File(a.check_store) as r:
            ids = r["cpg_idx"][:]; o = np.argsort(ids); ri = o[np.searchsorted(ids[o], cid)]; srt = np.argsort(ri)
            X = h["layer_dc7"][:].astype(np.float32); R = np.empty_like(X); R[srt] = r["embedding"][ri[srt]].astype(np.float32)
        cos = (X * R).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(R, axis=1))
        print(f"check dc7 vs {a.check_store}: min cosine {cos.min():.6f}, mean {cos.mean():.6f}", flush=True)
        assert cos.min() > 0.999, "dc7 does not reproduce the v2_pre latent store"
    tmp.replace(out)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
