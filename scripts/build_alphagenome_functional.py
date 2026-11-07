#!/usr/bin/env python3
"""Build alphagenome_functional_native: AlphaGenome's own track PREDICTIONS at each CpG (raw, no SVD/PCA).

Companion of scripts/build_alphagenome_embedding.py (same registry, same FASTA, same 524,288-bp tiles / 65,536-bp
margin / tile-assignment rule, hence the same context per CpG as alphagenome_locus.h5). Instead of the trunk
embedding, the human track heads are applied (weights local: HF google/alphagenome-all-folds, no API, no quota):

  tracks  = all non-padding human tracks of ATAC, DNASE, CAGE, RNA_SEQ, PROCAP, CHIP_HISTONE, CHIP_TF (4,430)
  excluded = splice-site/usage/junction heads, contact maps (not genome-track signal at the CpG); no methylation
            track exists in the human output metadata (checked 2026-10-10)
  value   = native head output ("predictions_<res>bp": softplus x softplus(learnt_scale), unscaled to the
            experimental-data scale with the stored per-track means; NO further transform)
  bin     = --res-mode finest (default): 1 bp at the cytosine for ATAC/DNASE/CAGE/RNA_SEQ/PROCAP (heads that have a
            1 bp output), 128 bp bin containing the cytosine for CHIP_HISTONE/CHIP_TF (heads only exist at 128 bp)
            --res-mode 128: every head at the 128 bp bin (sensitivity variant, use another --output)

The heads are position-wise linear, so they are evaluated only at the gathered CpG positions (trunk -> gather ->
heads in one jit); results are identical to slicing the full-tile head output (verified by --selftest).
Pre-registration: outputs/representation_audit/alphagenome_functional_choice_20261010.md

Output: /cpg_idx int64 [N] (ascending), /embedding float16 [N, 4430], <out>.json sidecar (sha256, native_dim, ...),
<out minus .h5>.tracks.tsv. Written to <out>.tmp.h5 (+ <out>.tmp.done.npy progress) and renamed at the end;
re-running the same command resumes from the last flushed tile.

  flock /data2/home/vcivale/.gpu_extract.lock <env>/python scripts/build_alphagenome_functional.py \
      --registry data/cpg/registries/array_cpg_map.parquet \
      --fasta /data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta \
      --output data/cache/representations/alphagenome_functional_native.h5
  smoke: add --limit 100 --output data/cache/representations/alphagenome_functional_smoke.h5
  env: /data2/home/vcivale/miniconda3/envs/cpg-repr-benchmark/bin/python (alphagenome_research, jax[cuda])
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
from pyfaidx import Fasta

CHUNK = 256  # CpGs per head call (fixed shape -> one compile)
HEADS = ["ATAC", "DNASE", "CAGE", "RNA_SEQ", "PROCAP", "CHIP_HISTONE", "CHIP_TF"]
FINEST_1BP = {"ATAC", "DNASE", "CAGE", "RNA_SEQ", "PROCAP"}  # heads defined at 1 bp; chip heads are 128 bp only


def tile_starts(length: int, window: int, margin: int) -> np.ndarray:  # identical to build_alphagenome_embedding.py
    stride = window - 2 * margin
    return np.arange(0, max(length - window, 0) + stride, stride)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def track_table(res_mode: str):
    """Columns of the store: (head, track name, strand, resolution, original index in head) for non-padding tracks."""
    from alphagenome.models import dna_model as api, dna_output
    from alphagenome_research.model.metadata import metadata as ml

    md = ml.load(api.Organism.HOMO_SAPIENS)
    rows = []
    for h in HEADS:
        ot = getattr(dna_output.OutputType, h)
        df, pad = md.get(ot), np.asarray(md.padding[ot])
        res = 1 if (res_mode == "finest" and h in FINEST_1BP) else 128
        for i in np.flatnonzero(~pad):
            r = df.iloc[i]
            rows.append(dict(head=h, resolution_bp=res, head_index=int(i), name=r["name"], strand=r["strand"],
                             biosample=r["biosample_name"], data_source=r["data_source"]))
    return pd.DataFrame(rows)


def load_model(device: str):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import jmp
    from alphagenome.models import dna_model as api
    from alphagenome_research.model import dna_model, embeddings as emb_lib, heads as heads_lib, model, one_hot_encoder

    dev = jax.devices("gpu")[0] if device == "cuda" else jax.devices(device)[0]
    m = dna_model.create_from_huggingface(
        "all_folds", organism_settings={api.Organism.HOMO_SAPIENS: dna_model.OrganismSettings()}, device=dev)
    # padded metadata exactly as dna_model.create() passed it to create_model (m._output_metadata_* is padding-filtered)
    from alphagenome_research.model.metadata import metadata as ml
    metadata = {api.Organism.HOMO_SAPIENS: ml.load(api.Organism.HOMO_SAPIENS)}
    policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")  # same as dna_model.create_model
    head_enums = [getattr(heads_lib.HeadName, h) for h in HEADS]

    class TrackHeads(model.AlphaGenome):
        """AlphaGenome restricted to the genome-track heads; same module/param names as forward_heads."""

        @hk.name_like("__call__")
        def track_heads(self, e1, e128, org):
            out = {}
            with hk.name_scope("head"):
                for hn in head_enums:
                    out[hn.value] = self._heads[hn](
                        emb_lib.Embeddings(embeddings_1bp=e1, embeddings_128bp=e128, embeddings_pair=None), org)
            return out

    @hk.transform_with_state
    def heads_fwd(e1, e128, org):
        with hk.mixed_precision.push_policy(model.AlphaGenome, policy):
            return TrackHeads(metadata).track_heads(e1, e128, org)

    enc = one_hot_encoder.DNAOneHotEncoder()
    org = jnp.zeros((1,), jnp.int32)
    return m, heads_fwd, enc, org, jax, jnp


def make_fn(device: str, res_mode: str, cols: pd.DataFrame):
    m, heads_fwd, enc, org, jax, jnp = load_model(device)
    # per head: (resolution key, indices of non-padding tracks) in the column order of `cols`
    plan = [(h.lower() if h != "RNA_SEQ" else "rna_seq", f"predictions_{int(g.resolution_bp.iloc[0])}bp",
             jnp.asarray(g.head_index.to_numpy())) for h, g in cols.groupby("head", sort=False)]

    @jax.jit
    def run(x, offs):  # x [1,S,4], offs [CHUNK] int32 (0-based positions in the tile)
        e = m._trunk_apply_fn(m._params, m._state, x, org)
        e1 = e.embeddings_1bp[:, offs]
        e128 = e.embeddings_128bp[:, offs // 128]
        out, _ = heads_fwd.apply(m._params, m._state, None, e1, e128, org)
        return jnp.concatenate([out[k][r][0][:, idx].astype(jnp.float32) for k, r, idx in plan], axis=1)

    def fn(seq: str, offsets: np.ndarray) -> np.ndarray:
        x = jnp.asarray(enc.encode(seq))[None]
        res = []
        for i in range(0, len(offsets), CHUNK):
            o = offsets[i:i + CHUNK]
            pad = CHUNK - len(o)
            o = np.concatenate([o, np.repeat(o[-1:], pad)]).astype(np.int32)
            res.append(np.asarray(run(x, jnp.asarray(o)))[:CHUNK - pad])
        return np.concatenate(res)

    return fn, (m, heads_fwd, enc, org, jax, jnp, plan)


def selftest(device: str, res_mode: str, cols: pd.DataFrame, L: int = 16384):
    """Compare the gathered-heads path with the official full apply (m._apply_fn) on a random L-bp sequence."""
    fn, (m, heads_fwd, enc, org, jax, jnp, plan) = make_fn(device, res_mode, cols)
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), L))
    offs = np.sort(rng.choice(np.arange(2048, L - 2048), 40, replace=False))
    mine = fn(seq, offs)
    e = m._trunk_apply_fn(m._params, m._state, jnp.asarray(enc.encode(seq))[None], org)
    full = m._heads_apply_fn(m._params, m._state, e.embeddings_1bp, e.embeddings_128bp, e.embeddings_pair, org)
    ref = []
    for h, g in cols.groupby("head", sort=False):
        key = h.lower()
        r = int(g.resolution_bp.iloc[0])
        a = np.asarray(full[key][f"predictions_{r}bp"][0]).astype(np.float32)
        ref.append(a[offs // r][:, g.head_index.to_numpy()])
    ref = np.concatenate(ref, axis=1)
    err = np.abs(mine - ref).max() / (np.abs(ref).max() + 1e-9)
    print(f"selftest: shape {mine.shape} vs {ref.shape}; max|diff|/max|ref| = {err:.3e}; max {np.abs(ref).max():.3g}")
    assert mine.shape == ref.shape and err < 2e-2, "gathered heads disagree with full apply"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", type=Path)
    p.add_argument("--fasta", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--window", type=int, default=524288)
    p.add_argument("--margin", type=int, default=65536)
    p.add_argument("--res-mode", choices=["finest", "128"], default="finest")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--region", default=None, help="smoke only: restrict to one chromosome and take the first --limit CpGs by position (few tiles)")
    p.add_argument("--flush-every", type=int, default=25, help="tiles between progress flushes")
    p.add_argument("--selftest", action="store_true", help="only validate heads path vs full apply on a 16 kb sequence")
    a = p.parse_args()

    cols = track_table(a.res_mode)
    print(f"{len(cols)} tracks:", cols.groupby("head", sort=False).size().to_dict(), flush=True)
    if a.selftest:
        return selftest(a.device, a.res_mode, cols)
    D = len(cols)

    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    if a.region:
        reg = reg[reg["chr"] == a.region].sort_values("pos").head(a.limit or len(reg))
    elif a.limit:
        reg = reg.sample(a.limit, random_state=0)
    reg = reg.sort_values("cpg_idx").reset_index(drop=True)  # row r of the store == r-th smallest cpg_idx
    reg["row"] = np.arange(len(reg))
    N = len(reg)
    fa = Fasta(str(a.fasta), as_raw=True, sequence_always_upper=True)
    embed, _ = make_fn(a.device, a.res_mode, cols)

    out = a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.h5")
    prog = out.with_suffix(".tmp.done.npy")
    if tmp.exists() and prog.exists():
        done = np.load(prog)
        assert done.shape == (N,), "stale progress file (different registry/limit): delete the .tmp files"
        f = h5py.File(tmp, "r+")
        print(f"resuming: {int(done.sum())}/{N} rows done", flush=True)
    else:
        done = np.zeros(N, bool)
        f = h5py.File(tmp, "w")
        f.create_dataset("cpg_idx", data=reg["cpg_idx"].to_numpy().astype(np.int64))
        f.create_dataset("embedding", shape=(N, D), dtype="float16", chunks=(min(1024, N), D))
    E = f["embedding"]

    stats = dict(n_clipped_fp16=0, n_nonfinite=0, n_tiles=0)
    t0, ntile_run = time.time(), 0
    tiles = []
    for chrom, g in reg.sort_values(["chr", "pos"]).groupby("chr", sort=False):
        L = len(fa[chrom])
        pos0 = g["pos"].to_numpy() - 1
        starts = tile_starts(L, a.window, a.margin)
        t = np.clip(np.rint((pos0 - a.window // 2) / (a.window - 2 * a.margin)).astype(int), 0, len(starts) - 1)
        for k in np.unique(t):
            tiles.append((chrom, L, int(starts[k]), g[t == k]))
    print(f"{len(tiles)} tiles", flush=True)
    for ti, (chrom, L, st, gg) in enumerate(tiles):
        rows = gg["row"].to_numpy()
        if done[rows].all():
            continue
        s = min(st, max(L - a.window, 0))
        seq = str(fa[chrom][s:min(s + a.window, L)])
        seq += "N" * (a.window - len(seq))
        off = gg["pos"].to_numpy() - 1 - s
        assert off.min() >= 0 and off.max() < a.window, (chrom, s)
        y = embed(seq, off)  # float32 [n, D]
        stats["n_nonfinite"] += int((~np.isfinite(y)).sum())
        stats["n_clipped_fp16"] += int((np.abs(y) > 65504).sum())
        y16 = np.clip(np.nan_to_num(y, nan=0.0, posinf=65504, neginf=-65504), -65504, 65504).astype(np.float16)
        o = np.argsort(rows)
        E[rows[o]] = y16[o]
        done[rows] = True
        ntile_run += 1
        if ntile_run % a.flush_every == 0 or ti == len(tiles) - 1:
            f.flush()
            np.save(prog, done)
            el = time.time() - t0
            print(f"{int(done.sum())}/{N} loci, tile {ti + 1}/{len(tiles)}, {el / ntile_run:.2f}s/tile, "
                  f"ETA {(len(tiles) - ti - 1) * el / ntile_run / 60:.1f} min, {stats}", flush=True)
    assert done.all(), "coverage lost: every registry CpG must be embedded"
    cidx = f["cpg_idx"][:]
    assert len(np.unique(cidx)) == N

    f.attrs.update(representation="alphagenome_functional_native", created_utc=datetime.now(timezone.utc).isoformat(),
                   source=str(a.registry), fasta=str(a.fasta), window=a.window, margin=a.margin, res_mode=a.res_mode,
                   patient_specific=False, supervision="supervised_multimodal_functional_genomics",
                   locus_fit_scope="external_pretrained", coordinate_convention="1-based position of CpG cytosine",
                   reference_build="GRCh38")
    f.close()
    tmp.replace(out)
    prog.unlink(missing_ok=True)
    tracks_tsv = out.with_suffix(".tracks.tsv")
    cols.to_csv(tracks_tsv, sep="\t", index_label="column")
    side = {
        "representation": out.stem, "extraction_mode": "functional_native",
        "definition": f"AlphaGenome human track-head predictions (native, unscaled-to-data-scale outputs, no transform): "
                      f"{D} non-padding tracks of {HEADS}; res-mode={a.res_mode} (1 bp at the cytosine for "
                      f"{sorted(FINEST_1BP)}, 128 bp bin for CHIP_*)",
        "native_dim": D, "embedding_dim": D, "n_loci": N, "genome_build": "GRCh38",
        "coordinate_convention": "registry pos = 1-based position of the CpG cytosine; tile offset = pos-1-tile_start",
        "window": a.window, "margin": a.margin, "tile_rule": "identical to scripts/build_alphagenome_embedding.py",
        "dtype": "float16", "checkpoint": "google/alphagenome-all-folds (HF, local cache)", "model_version": "all_folds",
        "tracks_table": str(tracks_tsv), "n_tracks_by_head": cols.groupby("head", sort=False).size().to_dict(),
        "methylation_tracks": 0, "excluded_heads": ["SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "CONTACT_MAPS"],
        "cpg_idx_sha256": hashlib.sha256(np.ascontiguousarray(cidx).tobytes()).hexdigest(),
        "patient_specific": False,
        "supervision": "supervised on ENCODE/FANTOM/GTEx functional tracks (not methylation); reference-sequence-only input",
        "locus_fit_scope": "external_pretrained", "n_missing": 0, **stats,
        "extraction_seconds": time.time() - t0, "created_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": file_sha256(out),
    }
    out.with_suffix(out.suffix + ".json").write_text(json.dumps(side, indent=2))
    print(json.dumps(side, indent=2))


if __name__ == "__main__":
    main()
