#!/usr/bin/env python3
"""Additive: extend the Enformer latent store (3072-d, float16) to the CpG union of the array/EPIC/WGBS registries on given chromosomes.

Same convention as scripts/build_enformer_embedding.py (reuses cpg_repr_benchmark.representations.enformer helpers: tiled windows,
bin of the cytosine, fp32 no TF32, trunk output before the human head). Rows already present in --base-store are copied unchanged;
only missing CpGs are extracted. Output: HDF5 `cpg_idx` (sorted ascending) / `embedding` (float16) + chromosome/coordinate + sidecar .json.
Never overwrites existing stores.

  flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_enformer_latent_union.py --chroms chr1 \
      --out data/cache/representations/enformer_latent_native_chr1_union.h5
  --dry-run only prints the universe / missing / window counts.  --verify-sample N re-extracts N already-stored CpGs and compares.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.dataset as pads
from pyfaidx import Fasta

from cpg_repr_benchmark.representations import enformer as E

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"


def universe(reg_dir: Path, chroms: list[str], sources: list[str]) -> pd.DataFrame:
    parts = []
    for s in sources:
        d = pads.dataset(str(reg_dir / f"{s}_cpg_map.parquet")).to_table(
            columns=["cpg_idx", "chr", "pos"], filter=pads.field("chr").isin(chroms)).to_pandas()
        d["src"] = s
        parts.append(d)
    allr = pd.concat(parts)
    chk = allr.groupby("cpg_idx").agg(n_pos=("pos", "nunique"), n_chr=("chr", "nunique"))
    if (chk.n_pos > 1).any() or (chk.n_chr > 1).any():
        raise ValueError("coordinate disagreement between registries")
    cnt = allr.groupby("src").size().to_dict()
    u = allr.drop_duplicates("cpg_idx")[["cpg_idx", "chr", "pos"]].sort_values("cpg_idx").reset_index(drop=True)
    print("per-source rows:", cnt, "union:", len(u), flush=True)
    return u


def run_windows(table: pd.DataFrame, fn, fasta, bw: int, sink, log) -> dict:
    """Stream tiled windows over `table` (prepare_table order); sink(rows_in_sorted_table_slice(a,e), latent_float32)."""
    t = E.prepare_table(table)
    n = len(t)
    pos = t["pos"].to_numpy(np.int64)
    chrom = t["chr"].to_numpy()
    tile = t["tile"].to_numpy(np.int64)
    ch = np.r_[True, (chrom[1:] != chrom[:-1]) | (tile[1:] != tile[:-1])]
    gstart = np.flatnonzero(ch)
    gend = np.r_[gstart[1:], n]
    bad = done = 0
    t0 = time.time()
    for b0 in range(0, len(gstart), bw):
        X, rows, spans = [], [], []
        for g in range(b0, min(b0 + bw, len(gstart))):
            a, e = gstart[g], gend[g]
            start = E.window_start(tile[a])
            idx, _ = E.fetch_window(fasta, chrom[a], start)
            off = pos[a:e] - 1 - start
            assert off.min() >= E.TILE_OFFSET_BINS * E.BIN + E.EDGE_BINS * E.BIN and \
                off.max() < (E.TILE_OFFSET_BINS + E.N_OUT_BINS - E.EDGE_BINS) * E.BIN, "tile rule violated"
            base, nxt, prev = idx[off], idx[np.minimum(off + 1, E.SEQ_LEN - 1)], idx[off - 1]
            bad += int((~(((base == 1) & (nxt == 2)) | ((base == 2) & (prev == 1)))).sum())
            X.append(E.one_hot(idx))
            rows.append(E.output_bin_index(pos[a:e]))
            spans.append((a, e))
        lat, fun = fn(np.stack(X), rows)
        if not np.isfinite(lat).all():
            raise FloatingPointError(f"non-finite output, window batch {b0}")
        if np.abs(lat).max() > E.FP16_MAX:
            raise FloatingPointError("value exceeds float16 range")
        r = 0
        for a, e in spans:
            sink(t.cpg_idx.to_numpy(np.int64)[a:e], lat[r:r + e - a])
            r += e - a
        done += r
        if (b0 // bw) % 20 == 0:
            el = time.time() - t0
            nb = b0 + len(spans)
            log(f"{done}/{n} loci, {nb}/{len(gstart)} windows, {el:.0f}s, eta {el / nb * (len(gstart) - nb):.0f}s, motif_bad={bad}")
    return {"n": n, "n_windows": len(gstart), "motif_bad": bad}


def load_fn(device):
    """Enformer fn as in the benchmark (fp32, TF32 off) but returning only the trunk latent (head skipped)."""
    import torch
    import transformers.modeling_utils as mu
    mu.check_torch_load_is_safe = lambda: None  # torch<2.6 refuses .bin; weights are the pinned cached official checkpoint
    fn_full, info = E.load_model(device)
    from enformer_pytorch import from_pretrained
    model = from_pretrained(E.MODEL_ID).eval().to(device)

    @torch.no_grad()
    def fn(x, rows):
        lat = model(torch.from_numpy(x).to(device), return_only_embeddings=True)
        lats = torch.cat([lat[i, torch.as_tensor(r, device=device)] for i, r in enumerate(rows)], 0)
        return lats.float().cpu().numpy(), None

    del fn_full
    return fn, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registries", default="data/cpg/registries")
    p.add_argument("--sources", default="array,epic,wgbs")
    p.add_argument("--chroms", default="chr1")
    p.add_argument("--base-store", default="data/cache/representations/enformer_latent_native.h5")
    p.add_argument("--fasta", default=FASTA)
    p.add_argument("--out")
    p.add_argument("--batch-windows", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-sample", type=int, default=0)
    a = p.parse_args()
    log = lambda m: print(m, flush=True)
    chroms = a.chroms.split(",")
    u = universe(Path(a.registries), chroms, a.sources.split(","))
    with h5py.File(a.base_store, "r") as h:
        bids = h["cpg_idx"][...].astype(np.int64)
        bchr, bpos = h["chromosome"][...].astype(str), h["coordinate"][...].astype(np.int64)
    border = np.argsort(bids)
    sids = bids[border]
    inb = np.isin(u.cpg_idx.to_numpy(), sids)
    missing = u[~inb].reset_index(drop=True)
    # overlapped coordinates must agree with the base store
    ov = u[inb]
    bp = border[np.searchsorted(sids, ov.cpg_idx.to_numpy())]
    if not (np.array_equal(bpos[bp], ov.pos.to_numpy()) and np.array_equal(bchr[bp], ov.chr.to_numpy().astype(str))):
        raise ValueError("coordinates of overlapping CpGs disagree between base store and registries")
    tiles = pd.Series(missing.chr + ":" + E.tile_of(missing.pos.to_numpy()).astype(str)).nunique()
    log(f"universe={len(u)} in_base={int(inb.sum())} missing={len(missing)} windows_to_run={tiles}")
    if a.dry_run:
        return
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    fasta = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    fn, info = load_fn(a.device)
    base = h5py.File(a.base_store, "r")

    if a.verify_sample:
        rng = np.random.default_rng(0)
        ovs = ov.iloc[rng.choice(len(ov), a.verify_sample, replace=False)]
        got = {}
        run_windows(ovs, fn, fasta, a.batch_windows, lambda ids, lat: got.update(zip(ids.tolist(), lat.astype(np.float16))), log)
        ids = np.array(sorted(got))
        rows = np.sort(border[np.searchsorted(sids, ids)])
        ref_ids = bids[rows]
        ref = base["embedding"][rows.tolist()].astype(np.float32)
        new = np.stack([got[i] for i in ref_ids]).astype(np.float32)
        d = np.abs(new - ref)
        log(f"VERIFY n={len(ids)} max_abs_diff={d.max():.4g} mean_abs_diff={d.mean():.4g} "
            f"allclose(rtol=1e-2,atol=1e-2)={np.allclose(new, ref, rtol=1e-2, atol=1e-2)} exact_equal_frac={(new == ref).mean():.4f}")
        return

    tmp = out.with_suffix(".tmp.h5")
    tmp.unlink(missing_ok=True)
    n = len(u)
    uids = u.cpg_idx.to_numpy(np.int64)
    with h5py.File(tmp, "w", rdcc_nbytes=1 << 30, rdcc_nslots=100003) as h:
        h.create_dataset("cpg_idx", data=uids)
        h.create_dataset("chromosome", data=u.chr.to_numpy().astype("S8"))
        h.create_dataset("coordinate", data=u.pos.to_numpy(np.int64))
        ds = h.create_dataset("embedding", shape=(n, E.LATENT_DIM), dtype="float16", chunks=(1024, E.LATENT_DIM))
        # 1) copy rows already computed (chunked, source rows read in increasing order)
        inb_pos = np.flatnonzero(inb)
        src_rows = border[np.searchsorted(sids, uids[inb_pos])]
        step = 16384
        for s in range(0, len(inb_pos), step):
            dst, src = inb_pos[s:s + step], src_rows[s:s + step]
            o = np.argsort(src)
            buf = np.empty((len(src), E.LATENT_DIM), np.float16)
            buf[o] = base["embedding"][src[o].tolist()]
            ds[dst.tolist()] = buf  # dst is increasing
            if (s // step) % 20 == 0:
                log(f"copied {s + len(dst)}/{len(inb_pos)} base rows")
        # 2) extract missing
        def sink(ids, lat):
            pos = np.searchsorted(uids, ids)
            o = np.argsort(pos)
            ds[pos[o].tolist()] = lat[o].astype(np.float16)

        st = run_windows(missing, fn, fasta, a.batch_windows, sink, log)
        if st["motif_bad"] / max(st["n"], 1) > 0.05:
            raise RuntimeError(f"coordinate audit failed: {st['motif_bad']}/{st['n']} motif mismatches")
        meta = json.loads(Path(a.base_store + ".json").read_text())
        meta.update(n_loci=int(n), n_loci_copied_from_base=int(inb.sum()), n_loci_extracted=int(len(missing)),
                    n_windows_extracted=st["n_windows"], n_motif_mismatch_extracted=st["motif_bad"],
                    union_chromosomes=chroms, union_sources=a.sources, base_store=str(Path(a.base_store).resolve()),
                    base_sha256=meta.get("sha256"), checkpoint=info["checkpoint"], checkpoint_revision=info["checkpoint_revision"],
                    torch_version=info["torch_version"], created_utc=datetime.now(timezone.utc).isoformat(),
                    n_cpgs_sharing_bin=None, n_windows=None, n_windows_with_padding=None, n_loci_in_padded_windows=None)
        meta.pop("sha256", None)
        h.attrs.update({k: ("" if v is None else (",".join(v) if isinstance(v, list) else v)) for k, v in meta.items()})
    tmp.replace(out)
    hsh = hashlib.sha256()
    with open(out, "rb") as f:
        while c := f.read(1 << 24):
            hsh.update(c)
    meta["sha256"] = hsh.hexdigest()
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"done {out} n={n}")


if __name__ == "__main__":
    main()
