"""Trivial / capacity-control locus representations for the B1/B2 baselines (all label-free, patient-independent).

Everything here produces the canonical store contract (`/cpg_idx` int64 + `/embedding` float16) consumed unchanged by
`HDF5RepresentationStore`, except the learnable lookup, whose store holds only a row index and whose table is an
`nn.Module` replacing the model's locus adapter through `apply_locus_adapter_hook` (opt-in, no-op by default).

No methylation value is read by any builder in this module.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

GENE_CLASSES = ("promoter", "exon", "intron", "intergenic")
CONTEXT_CLASSES = ("island", "shore", "shelf", "open_sea")
_FP16_MAX = 60000.0


# ----------------------------------------------------------------------------- store I/O
def write_store(path: Path, cpg_idx: np.ndarray, embedding: np.ndarray, meta: dict, dtype=np.float16) -> dict:
    """Write a canonical store (+ `.json` sidecar with sha256). Embedding must fit `dtype` (float16 default; float32 for the lookup row index)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    emb = np.asarray(embedding)
    if emb.ndim != 2 or emb.shape[0] != len(cpg_idx):
        raise ValueError(f"embedding shape {emb.shape} incompatible with {len(cpg_idx)} loci")
    if not np.isfinite(emb).all():
        raise ValueError("non-finite values in embedding")
    if np.dtype(dtype) == np.float16 and np.abs(emb).max() > _FP16_MAX:
        raise ValueError("embedding exceeds float16 range")
    tmp = path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as h:
        h.create_dataset("cpg_idx", data=np.asarray(cpg_idx, dtype=np.int64))
        h.create_dataset("embedding", data=emb.astype(dtype), chunks=(min(4096, len(emb)), emb.shape[1]))
    tmp.replace(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    info = {**meta, "dim": int(emb.shape[1]), "n_loci": len(cpg_idx), "sha256": digest.hexdigest(),
            "patient_specific": False}
    path.with_suffix(".h5.json").write_text(json.dumps(info, indent=2, sort_keys=True, default=str))
    return info


# ----------------------------------------------------------------------------- B1 builders
def constant_embedding(cpg_idx: np.ndarray) -> np.ndarray:
    """Locus-independent embedding: identical for every locus (carries no locus information)."""
    return np.ones((len(cpg_idx), 1), dtype=np.float32)


def lookup_index_embedding(cpg_idx: np.ndarray) -> np.ndarray:
    """Row index 0..N-1 (exact in float32, N << 2**24); read by `LookupLocusAdapter`, not by the model's Linear."""
    n = len(cpg_idx)
    if n >= 2**24:
        raise ValueError("too many loci for an exact float32 row index")
    return np.arange(n, dtype=np.float32)[:, None]


def annotation_embedding(cpg_idx: np.ndarray, covariates: pd.DataFrame, gene_onehot: np.ndarray) -> np.ndarray:  # noqa: F821
    """One-hot CpG context (4) + one-hot gene region (4) + z-scored TSS distance, GC, CpG density, log1p CpG density hg38.

    `covariates` must be indexed by cpg_idx (cols context, tss_dist, gc_content, cpg_density, cpg_density_hg38);
    `gene_onehot` is (N, 4) aligned to `cpg_idx`. z-scoring uses reference-genome-derived values only (no methylation).
    """
    import pandas as pd

    cov = covariates[["context", "tss_dist", "gc_content", "cpg_density", "cpg_density_hg38"]].reindex(cpg_idx)
    if cov.isna().any().any():
        raise ValueError("covariates do not cover every requested locus")
    ctx = pd.Categorical(cov["context"], categories=CONTEXT_CLASSES).codes
    if (ctx < 0).any():
        raise ValueError("unknown CpG context class")
    onehot_ctx = np.eye(len(CONTEXT_CLASSES), dtype=np.float32)[ctx]
    if gene_onehot.shape != (len(cpg_idx), len(GENE_CLASSES)) or not (gene_onehot.sum(1) == 1).all():
        raise ValueError("gene_onehot must be an exact one-hot (N, 4)")

    def z(x):
        x = np.asarray(x, dtype=np.float64)
        return ((x - x.mean()) / (x.std() + 1e-12)).astype(np.float32)

    cont = np.stack([z(cov["tss_dist"]), z(cov["gc_content"]), z(cov["cpg_density"]), z(np.log1p(cov["cpg_density_hg38"]))], 1)
    return np.concatenate([onehot_ctx, gene_onehot.astype(np.float32), cont], axis=1)


_BASE = np.full(256, -1, dtype=np.int8)
for _i, _b in enumerate(b"ACGT"):
    _BASE[_b] = _i


def kmer_frequencies(seqs: list[str], k: int) -> np.ndarray:
    """Normalised overlapping k-mer counts (A,C,G,T only; windows containing N are skipped per k-mer). Shape (n, 4**k)."""
    out = np.zeros((len(seqs), 4**k), dtype=np.float32)
    weights = 4 ** np.arange(k - 1, -1, -1, dtype=np.int64)
    for r, s in enumerate(seqs):
        codes = _BASE[np.frombuffer(s.upper().encode(), dtype=np.uint8)].astype(np.int64)
        if len(codes) < k:
            continue
        win = np.lib.stride_tricks.sliding_window_view(codes, k)
        ok = (win >= 0).all(1)
        if not ok.any():
            continue
        idx = (win[ok] * weights).sum(1)
        out[r] = np.bincount(idx, minlength=4**k) / ok.sum()
    return out


def gaussian_embedding(n: int, dim: int, seed: int) -> np.ndarray:
    """Fixed i.i.d. N(0,1) vectors, deterministic in (seed, dim); generated in chunks."""
    rng = np.random.default_rng([seed, dim])
    out = np.empty((n, dim), dtype=np.float16)
    for s in range(0, n, 16384):
        out[s : s + 16384] = rng.standard_normal((min(16384, n - s), dim), dtype=np.float32)
    return out


# ----------------------------------------------------------------------------- B2 projections
def _iter_chunks(embedding, chunk: int = 8192):
    for s in range(0, embedding.shape[0], chunk):
        yield s, np.asarray(embedding[s : s + chunk], dtype=np.float32)


def random_projection(embedding, dim: int, seed: int) -> np.ndarray:
    """Fixed Gaussian random projection R ~ N(0, 1/dim)^(D x dim) applied to the raw embedding (no centering)."""
    D = embedding.shape[1]
    R = np.random.default_rng([seed, D, dim]).standard_normal((D, dim), dtype=np.float32) / np.float32(np.sqrt(dim))
    out = np.empty((embedding.shape[0], dim), dtype=np.float32)
    Rt = torch.from_numpy(R)
    for s, x in _iter_chunks(embedding):
        out[s : s + len(x)] = (torch.from_numpy(x) @ Rt).numpy()
    return out


def pca_fit(embedding, fit_rows: np.ndarray, dim: int, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA (mean, top-`dim` eigenvectors, eigenvalues) fit ONLY on `fit_rows` (train loci); covariance in float64."""
    D = embedding.shape[1]
    if dim > D:
        raise ValueError(f"PCA dim {dim} exceeds source dim {D}")
    fit_rows = np.sort(np.asarray(fit_rows, dtype=np.int64))
    dev = torch.device(device)
    G = torch.zeros(D, D, dtype=torch.float64, device=dev)
    s1 = torch.zeros(D, dtype=torch.float64, device=dev)
    for s in range(0, len(fit_rows), 8192):
        rows = fit_rows[s : s + 8192]
        x = torch.from_numpy(np.asarray(embedding[rows], dtype=np.float32)).to(dev).double()
        G += x.T @ x
        s1 += x.sum(0)
    n = len(fit_rows)
    mean = s1 / n
    cov = (G - n * torch.outer(mean, mean)) / max(n - 1, 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)[:dim]
    V = evecs[:, order]
    idx = V.abs().argmax(0)  # deterministic sign
    V = V * torch.where(V[idx, torch.arange(dim, device=dev)] < 0, -1.0, 1.0)[None]
    return mean.float().cpu().numpy(), V.float().cpu().numpy(), evals[order].clamp_min(0).cpu().numpy()


def pca_transform(embedding, mean: np.ndarray, V: np.ndarray) -> np.ndarray:
    out = np.empty((embedding.shape[0], V.shape[1]), dtype=np.float32)
    m, Vt = torch.from_numpy(mean), torch.from_numpy(V)
    for s, x in _iter_chunks(embedding):
        out[s : s + len(x)] = ((torch.from_numpy(x) - m) @ Vt).numpy()
    return out


# ----------------------------------------------------------------------------- learnable lookup (model hook)
class LookupLocusAdapter(nn.Module):
    """Drop-in for `MaskedMethylomeReconstructor.locus_adapter`: free per-locus embedding table.

    Input (..., 1) = row index produced by `lookup_index_embedding`. Output mirrors the standard adapter tail
    (Embedding replaces LayerNorm+Linear, then GELU + LayerNorm), so downstream widths are identical.
    """

    def __init__(self, n_rows: int, dim: int):
        super().__init__()
        self.table = nn.Embedding(n_rows, dim)
        self.tail = nn.Sequential(nn.GELU(), nn.LayerNorm(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = x[..., 0].round().long()
        return self.tail(self.table(idx))


def apply_locus_adapter_hook(model: nn.Module, representation_cfg: dict) -> nn.Module:
    """Opt-in: `representation.locus_adapter: {type: lookup, n_rows: N}` swaps the adapter. Default (absent) = no-op."""
    spec = representation_cfg.get("locus_adapter")
    if not spec:
        return model
    kind = str(spec.get("type", "")).lower()
    if kind != "lookup":
        raise ValueError(f"unsupported representation.locus_adapter.type={kind!r}")
    latent = model.decoder.locus_proj[0].normalized_shape[0]
    model.locus_adapter = LookupLocusAdapter(int(spec["n_rows"]), int(latent))
    return model
