"""Enformer locus representations (native_frozen, reference-sequence only, patient-agnostic).

Model: EleutherAI/enformer-official-rough (enformer-pytorch port of the DeepMind Enformer, Avsec et al. 2021, trained on hg38).
Input 196,608 bp (one-hot ACGT, N = all zeros, as official), output 896 bins x 128 bp = 114,688 bp centre region, 5,313 human tracks.

Tensors (per CpG, taken at the 128 bp output bin that contains the cytosine; bin-level pooling is architecture forced):
  latent     'enformer_latent_native'     = 3072-d trunk output (final_pointwise incl. GELU, dropout off) right before the human head
  functional 'enformer_functional_native' = 5,313 human head outputs at that bin (raw softplus output, no extra transform)

Window rule (tiled, deterministic). Genome bins are 128 bp (bin = (pos0 // 128), pos0 = 0-based cytosine). Tile t = bin // 640.
Window t's 896 output bins are genome bins [640t-128, 640t+768); a CpG is read from output bin 128 + (bin - 640t) in [128, 768), i.e.
at least 128 output bins (16,384 bp) from either edge of the output region = >= 57,344 bp of sequence context each side (the
official input flank is 40,960 bp). Input start (0-based) = 128 * (640t - 448). Out-of-chromosome input is padded with N
(zeros), as official. Orientation: forward strand only, no shift / reverse-complement averaging.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

MODEL_ID = "EleutherAI/enformer-official-rough"
GENOME_BUILD = "GRCh38"
SEQ_LEN = 196_608
BIN = 128
N_OUT_BINS = 896
LATENT_DIM = 3072
N_TRACKS = 5313
TILE_BINS = 640
EDGE_BINS = 128  # output bins on each side that are never read
TILE_OFFSET_BINS = (SEQ_LEN // BIN - N_OUT_BINS) // 2  # 320 input bins before the first output bin
WINDOW_START_BINS = TILE_OFFSET_BINS + EDGE_BINS  # 448
FP16_MAX = 65000.0

_LUT = np.full(256, 4, np.uint8)  # 4 = N (any non-ACGT incl. IUPAC)
for _i, _b in enumerate(b"ACGT"):
    _LUT[_b] = _LUT[_b + 32] = _i


def cpg_bin(pos1: np.ndarray) -> np.ndarray:
    """128 bp genome bin of a 1-based cytosine position."""
    return (np.asarray(pos1, np.int64) - 1) // BIN


def tile_of(pos1: np.ndarray) -> np.ndarray:
    return cpg_bin(pos1) // TILE_BINS


def window_start(tile: int) -> int:
    """0-based start of the 196,608 bp input window of a tile (may be negative at a chromosome edge)."""
    return BIN * (TILE_BINS * int(tile) - WINDOW_START_BINS)


def output_bin_index(pos1: np.ndarray) -> np.ndarray:
    """Index (0..895) of the output bin holding the CpG, within its tile's window. Always in [128, 768)."""
    b = cpg_bin(pos1)
    return EDGE_BINS + (b - TILE_BINS * (b // TILE_BINS))


def centered_window_start(pos1: int) -> int:
    """Per-CpG centred rule (sensitivity only): the CpG's bin is output bin 448 of its own window."""
    return BIN * (int(cpg_bin(np.array([pos1]))[0]) - 768)


def fetch_window(fasta, chrom: str, start: int, length: int = SEQ_LEN) -> tuple[np.ndarray, int]:
    """uint8 base indices (A,C,G,T=0..3, N=4) for [start, start+length) with N padding outside the chromosome.

    Returns (indices, n_padded_bases)."""
    L = len(fasta[chrom])
    a, b = max(start, 0), min(start + length, L)
    out = np.full(length, 4, np.uint8)
    if b > a:
        raw = np.frombuffer(str(fasta[chrom][a:b]).encode(), np.uint8)
        out[a - start : b - start] = _LUT[raw]
    return out, length - max(b - a, 0)


def one_hot(idx: np.ndarray) -> np.ndarray:
    """[..., L] uint8 -> float32 [..., L, 4]; N -> all zeros (official Enformer convention)."""
    return (idx[..., None] == np.arange(4, dtype=np.uint8)).astype(np.float32)


def load_model(device: str = "cuda"):
    """Return (fn, info). fn(onehot float32 [B, 196608, 4] numpy) -> (latent [B, 896, 3072], track-head callable)."""
    import torch
    from enformer_pytorch import from_pretrained
    from huggingface_hub import snapshot_download

    model = from_pretrained(MODEL_ID).eval().to(device)  # sets the official TF gamma positional basis
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False  # full fp32 for fidelity
        torch.backends.cudnn.allow_tf32 = False
    head = model.heads["human"]
    snap = Path(snapshot_download(MODEL_ID))
    info = {"checkpoint": MODEL_ID, "checkpoint_revision": snap.name, "enformer_pytorch_version": _pkg_version("enformer-pytorch"),
            "torch_version": str(torch.__version__), "inference_dtype": "float32 (TF32 disabled)"}

    @torch.no_grad()
    def fn(x: np.ndarray, rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """x one-hot batch; rows[i] = output-bin indices to read from window i. Returns latent, functional (float32 numpy)."""
        lat = model(torch.from_numpy(x).to(device), return_only_embeddings=True)  # [B, 896, 3072]
        lats = torch.cat([lat[i, torch.as_tensor(r, device=device)] for i, r in enumerate(rows)], 0)
        return lats.float().cpu().numpy(), head(lats).float().cpu().numpy()

    return fn, info


def _pkg_version(name: str) -> str:
    from importlib.metadata import version
    try:
        return version(name)
    except Exception:  # pragma: no cover
        return "unknown"


def dummy_model() -> tuple[Callable, dict]:
    """Weight-free stand-in for tests: latent = hash-free deterministic function of the window's local one-hot content."""
    rng = np.random.default_rng(0)
    Wl = rng.standard_normal((4 * BIN, LATENT_DIM)).astype(np.float32) / 30
    Wf = rng.standard_normal((LATENT_DIM, N_TRACKS)).astype(np.float32) / 50

    def fn(x, rows):
        outs = []
        for i, r in enumerate(rows):
            core = x[i, TILE_OFFSET_BINS * BIN : (TILE_OFFSET_BINS + N_OUT_BINS) * BIN].reshape(N_OUT_BINS, 4 * BIN)
            outs.append(core[r] @ Wl)
        lat = np.concatenate(outs, 0)
        return lat, np.log1p(np.exp(lat @ Wf))

    return fn, {"checkpoint": "dummy", "checkpoint_revision": "none", "inference_dtype": "float32"}


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def prepare_table(cpg_table: pd.DataFrame) -> pd.DataFrame:
    """Sorted (chr, pos) table with columns cpg_idx, chr, pos (1-based cytosine). Duplicated cpg_idx is an error."""
    t = cpg_table[["cpg_idx", "chr", "pos"]].copy()
    if t.cpg_idx.duplicated().any():
        raise ValueError("duplicate cpg_idx in cpg_table")
    if t.isna().any().any():
        raise ValueError("missing chr/pos in cpg_table")  # missing loci must fail explicitly, never be dropped
    t["tile"] = tile_of(t["pos"].to_numpy())
    return t.sort_values(["chr", "pos"], kind="mergesort").reset_index(drop=True)


def extract_locus_representation(cpg_table: pd.DataFrame, fasta, config: dict) -> dict:
    """Stream tiled Enformer windows and write the latent and functional stores incrementally (chunked HDF5).

    config: output_latent, output_functional (Path), batch_windows (8), device ('cuda'), model (optional (fn, info) for tests),
            chunk_rows (4096), max_motif_mismatch_frac (0.05), log (callable). Never holds N x D in RAM.
    """
    log = config.get("log", lambda *_: None)
    t = prepare_table(cpg_table)
    n = len(t)
    fn, info = config.get("model") or load_model(config.get("device", "cuda"))
    bw = int(config.get("batch_windows", 8))
    outs = {k: Path(config[f"output_{k}"]) for k in ("latent", "functional")}
    dims = {"latent": LATENT_DIM, "functional": N_TRACKS}
    tmps = {k: p.with_suffix(".tmp.h5") for k, p in outs.items()}
    for p in outs.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise FileExistsError(f"{p} exists; refusing to overwrite")
    handles = {k: h5py.File(tmps[k], "w") for k in tmps}
    dsets = {}
    for k, h in handles.items():
        h.create_dataset("cpg_idx", data=t.cpg_idx.to_numpy(np.int64))
        h.create_dataset("chromosome", data=t["chr"].to_numpy().astype("S8"))
        h.create_dataset("coordinate", data=t["pos"].to_numpy(np.int64))
        dsets[k] = h.create_dataset("embedding", shape=(n, dims[k]), dtype="float16",
                                    chunks=(min(1024, n), dims[k]))
    pos = t["pos"].to_numpy(np.int64)
    chrom = t["chr"].to_numpy()
    tile = t["tile"].to_numpy(np.int64)
    # groups of consecutive rows with identical (chr, tile)
    key_change = np.r_[True, (chrom[1:] != chrom[:-1]) | (tile[1:] != tile[:-1])]
    gstart = np.flatnonzero(key_change)
    gend = np.r_[gstart[1:], n]
    n_windows, n_padded_windows, n_padded_loci, n_motif_bad, n_done = len(gstart), 0, 0, 0, 0
    peak = {"gpu_mem_gb": 0.0}
    for b0 in range(0, len(gstart), bw):
        gs = range(b0, min(b0 + bw, len(gstart)))
        X, rows, spans = [], [], []
        for g in gs:
            a, e = gstart[g], gend[g]
            start = window_start(tile[a])
            idx, npad = fetch_window(fasta, chrom[a], start)
            off = pos[a:e] - 1 - start
            assert off.min() >= TILE_OFFSET_BINS * BIN + EDGE_BINS * BIN and off.max() < (TILE_OFFSET_BINS + N_OUT_BINS - EDGE_BINS) * BIN, "tile rule violated"
            base, nxt = idx[off], idx[np.minimum(off + 1, SEQ_LEN - 1)]
            prev = idx[off - 1]
            ok = ((base == 1) & (nxt == 2)) | ((base == 2) & (prev == 1))  # C of CpG, or G of CpG (minus-strand cytosine)
            n_motif_bad += int((~ok).sum())
            if npad:
                n_padded_windows += 1
                n_padded_loci += int(e - a)
            X.append(one_hot(idx))
            rows.append(output_bin_index(pos[a:e]))
            spans.append((a, e))
        lat, fun = fn(np.stack(X), rows)
        if not (np.isfinite(lat).all() and np.isfinite(fun).all()):
            raise FloatingPointError(f"non-finite Enformer output in window batch starting at group {b0}")
        if max(np.abs(lat).max(), np.abs(fun).max()) > FP16_MAX:
            raise FloatingPointError("value exceeds float16 range")
        r = 0
        for a, e in spans:
            dsets["latent"][a:e] = lat[r : r + e - a].astype(np.float16)
            dsets["functional"][a:e] = fun[r : r + e - a].astype(np.float16)
            r += e - a
        n_done += r
        if b0 == 0:
            try:
                import torch
                peak["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            except Exception:
                pass
            import resource
            peak["cpu_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            log(f"first batch done; peak {peak}")
        if (b0 // bw) % 200 == 0:
            log(f"{n_done}/{n} loci, {b0 + len(gs)}/{n_windows} windows, motif_bad={n_motif_bad}")
    bad_frac = n_motif_bad / max(n, 1)
    if bad_frac > config.get("max_motif_mismatch_frac", 0.05):
        for h in handles.values():
            h.close()
        raise RuntimeError(f"coordinate audit failed: {n_motif_bad}/{n} CpG motif mismatches (genome build/offset problem)")
    # CpGs sharing a 128 bp bin with another CpG
    bins = pd.Series(chrom.astype(str)) + ":" + pd.Series(cpg_bin(pos)).astype(str)
    n_share = int((bins.groupby(bins).transform("size") > 1).sum())
    meta_common = dict(
        n_loci=int(n), genome_build=GENOME_BUILD, source=MODEL_ID, context_length=SEQ_LEN, bin_resolution_bp=BIN,
        n_output_bins=N_OUT_BINS, n_human_tracks=N_TRACKS, coordinate_convention="1-based position of CpG cytosine; bin=(pos-1)//128",
        pooling_rule="no pooling: value of the single 128 bp output bin containing the cytosine (bin-level is architecture-forced)",
        orientation="forward (+) strand only; no reverse-complement or shift averaging", window_rule=f"tiled: tile=bin//{TILE_BINS}, read output bins [{EDGE_BINS},{N_OUT_BINS - EDGE_BINS}), >=57344 bp context",
        padding="N (all-zero one-hot) outside chromosome", dtype="float16", n_missing=0, n_cpgs_sharing_bin=n_share,
        n_windows=int(n_windows), n_windows_with_padding=int(n_padded_windows), n_loci_in_padded_windows=int(n_padded_loci),
        n_motif_mismatch=int(n_motif_bad), patient_specific=False, supervision="supervised_multimodal_functional_genomics",
        locus_fit_scope="external_pretrained", **{k: v for k, v in info.items()},
    )
    kinds = {
        "latent": dict(representation="enformer_latent_native", native_dim=LATENT_DIM, extraction_mode="trunk output (final_pointwise, 3072-d) before human head, at CpG bin"),
        "functional": dict(representation="enformer_functional_native", native_dim=N_TRACKS, extraction_mode="human head softplus output (5313 tracks), raw, at CpG bin"),
    }
    summary = {"peak": peak, **{k: v for k, v in meta_common.items()}}
    for k in outs:
        meta = {**meta_common, **kinds[k], "created_utc": datetime.now(timezone.utc).isoformat()}
        handles[k].attrs.update({a: (v if v is not None else "") for a, v in meta.items()})
        handles[k].close()
        tmps[k].replace(outs[k])
        meta["sha256"] = sha256_file(outs[k])
        outs[k].with_suffix(outs[k].suffix + ".json").write_text(json.dumps(meta, indent=2, default=str))
        summary[f"sha256_{k}"] = meta["sha256"]
    return summary
