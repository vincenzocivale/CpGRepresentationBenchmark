"""Borzoi (Linder et al.) locus representation extractor (native_frozen, reference-sequence only).

Per CpG: the vector at the 32-bp Borzoi output bin containing the cytosine, from the GRCh38 reference sequence only.
  * latent     : 1920-d tensor feeding the human head (output of `final_joined_convs`, post-GELU), ONE replicate.
  * functional : the 7,611 human head outputs (softplus, model-native squashed scale), mean over the replicates.
Geometry (Borzoi): input 524,288 bp -> output 6,144 bins x 32 bp covering the central 196,608 bp (163,840 bp cropped each side).
Tiling: the chromosome is cut into CORE-bp core tiles (default 98,304 = 3,072 bins); tile k's output window is centred on its core
[k*CORE, (k+1)*CORE), so every CpG sees >= (OUT_BP-CORE)/2 + CROP = 212,992 bp of context on both sides; chromosome ends are N-padded
(all-zero one-hot, as in the official pipeline). Nothing here reads patient data or methylation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd

SEQ_LEN = 524_288
BIN_BP = 32
OUT_BINS = 6_144
OUT_BP = OUT_BINS * BIN_BP  # 196,608
CROP_BP = (SEQ_LEN - OUT_BP) // 2  # 163,840
LATENT_DIM = 1920
N_HUMAN_TRACKS = 7_611
DEFAULT_CORE = 98_304
GENOME_BUILD = "GRCh38"
HF_REPO = "johahi/borzoi-replicate-{r}"

_LUT = np.zeros((256, 4), np.float32)
for _i, _b in enumerate(b"ACGT"):
    _LUT[_b, _i] = _LUT[_b + 32, _i] = 1.0  # N / other -> all-zero


@dataclass
class BorzoiExtractConfig:
    latent_path: Path | None = None
    functional_path: Path | None = None
    replicates: tuple[int, ...] = (0, 1, 2, 3)  # functional = mean over these
    latent_replicate: int = 0  # prespecified (lowest index)
    core: int = DEFAULT_CORE
    batch_tiles: int = 4
    device: str = "cuda"
    precision: str = "fp16"  # trunk autocast: fp32 | bf16 | fp16 (head always fp32)
    dtype: str = "float16"
    on_missing: str = "error"  # error | skip (skip counts and records the dropped loci)
    chunk_rows: int = 2048
    flush_every_tiles: int = 200
    resume: bool = True
    limit: int | None = None
    extra_attrs: dict = field(default_factory=dict)
    log: Callable[[str], None] = print


# ----------------------------------------------------------------------------- geometry (pure, unit-tested)
def tile_of(pos0: np.ndarray, core: int = DEFAULT_CORE) -> np.ndarray:
    return np.asarray(pos0, dtype=np.int64) // core


def window_start(tile: int, core: int = DEFAULT_CORE) -> int:
    """0-based genomic start of the 524,288-bp input window of tile `tile` (may be negative -> N pad)."""
    return int(tile) * core - (OUT_BP - core) // 2 - CROP_BP


def local_bin(pos0: np.ndarray, tile: int, core: int = DEFAULT_CORE) -> np.ndarray:
    """Output-bin index (0..6143) of 0-based position(s) within tile `tile`'s output window."""
    out_start = window_start(tile, core) + CROP_BP
    return (np.asarray(pos0, dtype=np.int64) - out_start) // BIN_BP


def global_bin(pos0: np.ndarray) -> np.ndarray:
    return np.asarray(pos0, dtype=np.int64) // BIN_BP


def one_hot_window(fasta, chrom: str, start: int, length: int = SEQ_LEN) -> np.ndarray:
    """[4, length] float32 one-hot of fasta[chrom][start:start+length], out-of-chromosome and non-ACGT -> zeros."""
    clen = len(fasta[chrom])
    lo, hi = max(start, 0), min(start + length, clen)
    x = np.zeros((length, 4), np.float32)
    if hi > lo:
        raw = np.frombuffer(str(fasta[chrom][lo:hi]).encode(), np.uint8)
        x[lo - start: hi - start] = _LUT[raw]
    return np.ascontiguousarray(x.T)


# ----------------------------------------------------------------------------- model runner
class BorzoiRunner:
    """Loads the HF borzoi-pytorch replicates; __call__(onehot [B,4,L], bins list[B] of int arrays) -> latent, functional."""

    def __init__(self, replicates=(0, 1, 2, 3), latent_replicate=0, device="cuda", precision="fp16"):
        import torch
        from borzoi_pytorch import Borzoi

        self.torch, self.device, self.precision = torch, torch.device(device), precision
        self.replicates, self.latent_replicate = tuple(replicates), latent_replicate
        self.latent_dim, self.n_tracks = LATENT_DIM, N_HUMAN_TRACKS
        self.models, self.revisions = {}, {}
        needed = sorted(set(self.replicates) | {latent_replicate})
        for r in needed:
            m = Borzoi.from_pretrained(HF_REPO.format(r=r)).to(self.device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models[r] = m
            self.revisions[r] = getattr(m.config, "_commit_hash", None)
        self.metadata = {"checkpoints": [HF_REPO.format(r=r) for r in needed], "borzoi_pytorch": _pkg_version("borzoi-pytorch")}

    def _forward(self, model, x, bins):
        torch = self.torch
        dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[self.precision]
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            emb = model.get_embs_after_crop(x)  # [B,1536,6144]
            lat, fun = [], []
            for b, idx in enumerate(bins):
                z = emb[b][:, idx].unsqueeze(0)  # [1,1536,n]
                z = model.final_joined_convs(z)  # [1,1920,n]  (pre-head)
                lat.append(z[0].float().T)
                with torch.autocast("cuda", enabled=False):
                    fun.append(model.final_softplus(model.human_head(z.float()))[0].T)
        return lat, fun

    def __call__(self, onehot: np.ndarray, bins: list[np.ndarray]):
        torch = self.torch
        x = torch.from_numpy(onehot).to(self.device)
        idx = [torch.from_numpy(np.asarray(b, np.int64)).to(self.device) for b in bins]
        latent, fsum = None, None
        for r in self.replicates:
            lat, fun = self._forward(self.models[r], x, idx)
            if r == self.latent_replicate:
                latent = lat
            fsum = fun if fsum is None else [a + b for a, b in zip(fsum, fun)]
        if latent is None:
            latent, _ = self._forward(self.models[self.latent_replicate], x, idx)
        n = float(len(self.replicates))
        return [l.cpu().numpy() for l in latent], [(f / n).cpu().numpy() for f in fsum]


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # noqa: BLE001
        return "unknown"


# ----------------------------------------------------------------------------- HDF5 streaming writer
class _Store:
    def __init__(self, final: Path, dim: int, dtype: str, chunk_rows: int, resume_rows: int):
        self.final, self.dim, self.dtype = Path(final), dim, np.dtype(dtype)
        self.part = self.final.with_name(self.final.name + ".partial")
        self.final.parent.mkdir(parents=True, exist_ok=True)
        mode = "r+" if resume_rows and self.part.exists() else "w"
        self.h = h5py.File(self.part, mode)
        if mode == "w":
            self.h.create_dataset("cpg_idx", shape=(0,), maxshape=(None,), dtype="int64", chunks=(chunk_rows * 4,))
            self.h.create_dataset("embedding", shape=(0, dim), maxshape=(None, dim), dtype=self.dtype,
                                  chunks=(chunk_rows, dim), compression="gzip", compression_opts=1)
        else:
            for k in ("cpg_idx", "embedding"):
                self.h[k].resize(resume_rows, axis=0)
        self.n = resume_rows

    def append(self, ids: np.ndarray, emb: np.ndarray) -> None:
        m = len(ids)
        self.h["cpg_idx"].resize(self.n + m, axis=0)
        self.h["embedding"].resize(self.n + m, axis=0)
        self.h["cpg_idx"][self.n:self.n + m] = ids
        self.h["embedding"][self.n:self.n + m] = emb.astype(self.dtype)
        self.n += m

    def flush(self) -> None:
        self.h.flush()

    def finish(self, attrs: dict) -> str:
        self.h.attrs.update({k: (v if isinstance(v, (int, float, str, bool, np.generic)) else json.dumps(v)) for k, v in attrs.items()})
        self.h.close()
        self.part.replace(self.final)
        return file_sha256(self.final)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- main entry
def plan_loci(cpg_table: pd.DataFrame, fasta, core: int, on_missing: str):
    """Sort loci, resolve tile/bin, drop or reject loci outside the reference. Returns (table, missing_table)."""
    t = cpg_table[["cpg_idx", "chr", "pos"]].copy()
    if t.cpg_idx.duplicated().any():
        raise ValueError("duplicate cpg_idx in the CpG table")
    clen = {c: len(fasta[c]) for c in t["chr"].unique() if c in fasta.keys()}
    pos0 = t["pos"].to_numpy(np.int64) - 1  # registry: 1-based cytosine
    ok = np.array([(c in clen) and 0 <= p < clen[c] for c, p in zip(t["chr"], pos0)], dtype=bool)
    missing = t[~ok]
    if len(missing) and on_missing == "error":
        raise ValueError(f"{len(missing)} loci fall outside the reference (e.g. {missing.head(3).values.tolist()}); "
                         "fail explicitly instead of narrowing the universe")
    t = t[ok].copy()
    t["pos0"] = pos0[ok]
    t["tile"] = tile_of(t["pos0"].to_numpy(), core)
    t["chrom_len"] = t["chr"].map(clen).astype(np.int64)
    t = t.sort_values(["chr", "tile", "pos0"], kind="stable").reset_index(drop=True)
    return t, missing


def extract_locus_representation(cpg_table: pd.DataFrame, fasta, config: BorzoiExtractConfig, runner=None) -> dict:
    """Stream the Borzoi vectors of every CpG in `cpg_table` (cols cpg_idx, chr, pos[1-based]) into HDF5 stores.

    Writes config.latent_path and/or config.functional_path (canonical /cpg_idx + /embedding + attrs + .json sidecar).
    Returns a stats dict (paths, sha256, counts). Raises on NaN/Inf or coordinate mismatch.
    """
    if config.latent_path is None and config.functional_path is None:
        raise ValueError("set latent_path and/or functional_path")
    from pyfaidx import Fasta
    if isinstance(fasta, (str, Path)):
        fasta = Fasta(str(fasta), as_raw=True, sequence_always_upper=True)
    table = cpg_table if config.limit is None else cpg_table.sample(config.limit, random_state=0)
    t, missing = plan_loci(table, fasta, config.core, config.on_missing)
    if runner is None:
        runner = BorzoiRunner(config.replicates, config.latent_replicate, config.device, config.precision)
    n = len(t)
    edge_window = (np.array([window_start(k, config.core) for k in t.tile]) < 0) | \
                  (np.array([window_start(k, config.core) for k in t.tile]) + SEQ_LEN > t.chrom_len.to_numpy())
    near_end = (t.pos0.to_numpy() < CROP_BP) | (t.pos0.to_numpy() >= t.chrom_len.to_numpy() - CROP_BP)
    gbin = global_bin(t.pos0.to_numpy())
    key = pd.Series(t["chr"].astype(str) + ":" + pd.Series(gbin).astype(str))
    n_shared = int(key.duplicated(keep=False).sum())

    # tile list in deterministic order
    groups = list(t.groupby(["chr", "tile"], sort=False).indices.items())
    row_end = np.cumsum([len(ix) for _, ix in groups])
    prog_path = (Path(config.latent_path or config.functional_path)).with_name(
        Path(config.latent_path or config.functional_path).name + ".progress.json")
    start_tile, rows_done = 0, 0
    if config.resume and prog_path.exists():
        pr = json.loads(prog_path.read_text())
        start_tile, rows_done = pr["tiles_done"], pr["rows_done"]
        config.log(f"resuming at tile {start_tile} ({rows_done} rows)")
    stores = {}
    if config.latent_path is not None:
        stores["latent"] = _Store(config.latent_path, runner.latent_dim, config.dtype, config.chunk_rows, rows_done)
    if config.functional_path is not None:
        stores["functional"] = _Store(config.functional_path, runner.n_tracks, config.dtype, config.chunk_rows, rows_done)

    def commit(tiles_done: int, force=False):
        for s in stores.values():
            s.flush()
        rows = stores[next(iter(stores))].n
        prog_path.write_text(json.dumps({"tiles_done": tiles_done, "rows_done": rows}))

    B = config.batch_tiles
    for i0 in range(start_tile, len(groups), B):
        batch = groups[i0:i0 + B]
        xs, bins, rows = [], [], []
        for (chrom, tile), ix in batch:
            pos0 = t.pos0.to_numpy()[ix]
            s = window_start(tile, config.core)
            xs.append(one_hot_window(fasta, chrom, s))
            lb = local_bin(pos0, tile, config.core)
            if lb.min() < 0 or lb.max() >= OUT_BINS:
                raise AssertionError(f"coordinate mismatch: bin outside output window ({chrom}, tile {tile})")
            # centred-core guarantee
            assert (pos0 - s >= CROP_BP + (OUT_BP - config.core) // 2).all() and (pos0 - s < SEQ_LEN - CROP_BP - (OUT_BP - config.core) // 2).all()
            bins.append(lb)
            rows.append(ix)
        lat, fun = runner(np.stack(xs), bins)
        for j, ix in enumerate(rows):
            ids = t.cpg_idx.to_numpy()[ix]
            for name, arr in (("latent", lat[j]), ("functional", fun[j])):
                if name in stores:
                    if not np.isfinite(arr).all():
                        raise FloatingPointError(f"non-finite {name} values in tile {batch[j][0]}")
                    stores[name].append(ids, arr)
        done = i0 + len(batch)
        if (done // B) % max(config.flush_every_tiles // B, 1) == 0 or done >= len(groups):
            commit(done)
            config.log(f"tiles {done}/{len(groups)} rows {stores[next(iter(stores))].n}/{n}")

    commit(len(groups))
    result = {"n_loci": n, "n_missing": int(len(missing)), "n_tiles": len(groups), "n_loci_sharing_32bp_bin": n_shared,
              "n_loci_window_overlaps_chrom_edge_Npad": int(edge_window.sum()),
              "n_loci_within_163840bp_of_chrom_end": int(near_end.sum())}
    attrs_common = dict(
        genome_build=GENOME_BUILD, coordinate_convention="1-based position of CpG cytosine; bin = (pos-1)//32 on the 32-bp grid",
        chromosome_column="chr", coordinate_column="pos", context_length=SEQ_LEN, output_bin_bp=BIN_BP, output_bins=OUT_BINS,
        output_window_bp=OUT_BP, tile_core_bp=config.core, patient_specific=False, supervision="supervised_multimodal_functional_genomics",
        locus_fit_scope="external_pretrained", orientation="forward strand only (no RC, no shift averaging)",
        dtype=config.dtype, precision=config.precision, missing_count=int(len(missing)), source="borzoi-pytorch",
        created_utc=datetime.now(timezone.utc).isoformat(), **result, **runner.metadata, **config.extra_attrs)
    out = {}
    if "latent" in stores:
        a = dict(attrs_common, representation="borzoi_latent_native", native_dim=runner.latent_dim, extraction_mode="latent",
                 pooling_rule="1920-d pre-head tensor (post-GELU final_joined_convs) at the 32-bp bin containing the cytosine",
                 ensemble_policy=f"single replicate {config.latent_replicate} (prespecified; latents of replicates are not channel-aligned)",
                 replicate=config.latent_replicate, checkpoints=[HF_REPO.format(r=config.latent_replicate)])
        out["latent"] = _finish(stores["latent"], config.latent_path, a)
    if "functional" in stores:
        a = dict(attrs_common, representation="borzoi_functional_native", native_dim=runner.n_tracks, extraction_mode="functional",
                 pooling_rule="human head output (softplus, squashed scale, NOT inverse-transformed) at the 32-bp bin containing the cytosine",
                 ensemble_policy=f"arithmetic mean of replicates {list(config.replicates)}", replicates=list(config.replicates))
        out["functional"] = _finish(stores["functional"], config.functional_path, a)
    prog_path.unlink(missing_ok=True)
    result["stores"] = out
    return result


def _finish(store: _Store, path: Path, attrs: dict) -> dict:
    sha = store.finish(dict(attrs, rows=store.n))
    attrs = dict(attrs, sha256=sha, rows=store.n)
    Path(str(path) + ".json").write_text(json.dumps({k: (v if isinstance(v, (int, float, str, bool, list, dict)) else str(v))
                                                      for k, v in attrs.items()}, indent=2))
    return {"path": str(path), "sha256": sha, "rows": store.n}
