"""B4: genome-wide binary peak raster (128 bp bins, bit-packed over tracks) and readers.

Layout: ``raster_<chrom>.npy`` uint8 [n_bins, ceil(T/8)], track t is bit ``7 - (t & 7)`` of byte ``t >> 3``
(numpy packbits big-endian convention). T = 4,165 ENCODE experiments in ``feature_inventory.csv`` order
(feature_column). A bin is 1 when any replicated-peak interval of the track overlaps it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BIN = 128
HELDOUT = ("chr8", "chr9")
AUTOSOMES = tuple(f"chr{i}" for i in range(1, 23))


def n_bins(length: int, bin_size: int = BIN) -> int:
    return -(-length // bin_size)


def intervals_to_bins(starts, ends, nb: int, bin_size: int = BIN) -> np.ndarray:
    """Boolean coverage [nb] of half-open 0-based bp intervals rasterised to bins (any overlap)."""
    starts = np.asarray(starts, np.int64)
    ends = np.asarray(ends, np.int64)
    keep = ends > starts
    b0 = np.clip(starts[keep] // bin_size, 0, nb)
    b1 = np.clip((ends[keep] - 1) // bin_size + 1, 0, nb)
    diff = np.zeros(nb + 1, np.int32)
    np.add.at(diff, b0, 1)
    np.add.at(diff, b1, -1)
    return np.cumsum(diff[:nb]) > 0


def pack_into(buf: np.ndarray, t: int, cov: np.ndarray) -> None:
    buf[:, t >> 3] |= (cov.astype(np.uint8) << (7 - (t & 7))).astype(np.uint8)


def unpack(raster: np.ndarray, bins: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """raster [nb, B] bit-packed; bins [n] (int, may be [n,1]-broadcastable to [n,K]); cols [K] -> uint8 [n,K]."""
    cols = np.asarray(cols, np.int64)
    bins = np.asarray(bins, np.int64)
    if bins.ndim == 1:
        bins = bins[:, None]
    byte = raster[bins, (cols >> 3)[None, :]]
    return ((byte >> (7 - (cols & 7))[None, :]) & 1).astype(np.uint8)


def circular_shift_bins(bins: np.ndarray, shifts: np.ndarray, nb: int) -> np.ndarray:
    """Per-track circular shift: value for track k at bin b is the raster at (b - shifts[k]) mod nb. -> [n,K]."""
    return (np.asarray(bins, np.int64)[:, None] - np.asarray(shifts, np.int64)[None, :]) % nb


def draw_shifts(n_tracks: int, nb_by_chrom: dict, seed: int, min_shift_bp: int = 1_000_000, bin_size: int = BIN) -> dict:
    """Independent uniform shift in [min_shift, nb) bins per (chrom, track); deterministic in seed."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in sorted(nb_by_chrom):
        lo = min(min_shift_bp // bin_size, nb_by_chrom[c] // 4)
        out[c] = rng.integers(lo, nb_by_chrom[c], size=n_tracks, dtype=np.int64)
    return out


class Raster:
    """Lazy memmap access to all chromosomes."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._m: dict = {}

    def chrom(self, c: str) -> np.ndarray:
        if c not in self._m:
            self._m[c] = np.load(self.root / f"raster_{c}.npy", mmap_mode="r")
        return self._m[c]

    def read(self, c: str, bins, cols, shifts: np.ndarray | None = None) -> np.ndarray:
        r = self.chrom(c)
        b = np.asarray(bins, np.int64)
        if shifts is None:
            return unpack(r, b, cols)
        idx = circular_shift_bins(b, np.asarray(shifts)[np.asarray(cols)], r.shape[0])
        return unpack(r, idx, cols)
