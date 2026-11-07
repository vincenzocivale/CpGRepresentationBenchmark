"""B4 Level 1 building blocks: window sampling, MLM masking, arm specs, target sources. Pure/numpy where possible (testable)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cpg_repr_benchmark.b4.genome import AUTOSOMES, BIN, HELDOUT, Raster
from cpg_repr_benchmark.b4.seqfeat import apply_channels, fit_channels

MASK_ID = 2
ACGT_IDS = np.array([6, 7, 8, 9])


@dataclass
class ArmSpec:
    name: str
    mode: str  # none | true | shift | seq
    groups: tuple = ("histone", "dnase")
    dose: float = 1.0
    draw: int = 0
    exclude_cancer: bool = False
    lam_on: bool = True


def parse_arm(name: str) -> ArmSpec:
    if name == "A":
        return ArmSpec("A", "none", lam_on=False)
    if name == "B":
        return ArmSpec("B", "true")
    if name == "C":
        return ArmSpec("C", "shift")
    if name == "D":
        return ArmSpec("D", "seq")
    if name == "B_S1":
        return ArmSpec("B_S1", "true", exclude_cancer=True)
    if name.startswith("E_dose"):  # E_dose10_d0
        body = name[len("E_dose"):]
        pct, _, d = body.partition("_d")
        return ArmSpec(name, "true", dose=int(pct) / 100.0, draw=int(d or 0))
    if name in ("E_hist", "E_dnase", "E_tf"):
        return ArmSpec(name, "true", groups={"E_hist": ("histone",), "E_dnase": ("dnase",), "E_tf": ("tf",)}[name])
    raise ValueError(name)


def select_tracks(table, spec: ArmSpec, flags=None, seed: int = 0) -> np.ndarray:
    """Raster bit indices used as targets. table: DataFrame with bit, group. Dose draws are random but fixed by (seed, draw)."""
    m = table.group.isin(spec.groups).to_numpy()
    if spec.exclude_cancer:
        m &= ~flags.excl_cancer.to_numpy()
    cols = table.bit.to_numpy()[m]
    if spec.dose < 1.0:
        rng = np.random.default_rng(10_000 * (seed + 1) + spec.draw)
        cols = np.sort(rng.choice(cols, size=round(len(cols) * spec.dose), replace=False))
    return cols


def sample_windows(seed: int, n: int, lengths: dict, window: int, accept=None):
    """n windows (chrom, start bp multiple of BIN), uniform over autosome bases; identical for every arm given seed."""
    rng = np.random.default_rng(seed)
    chroms = [c for c in AUTOSOMES if c in lengths]
    w = np.array([lengths[c] - window for c in chroms], float)
    out = []
    while len(out) < n:
        c = chroms[rng.choice(len(chroms), p=w / w.sum())]
        s = int(rng.integers(0, (lengths[c] - window) // BIN)) * BIN
        if accept is None or accept(c, s):
            out.append((c, s))
    return out


def mlm_mask(tokens: np.ndarray, rng: np.random.Generator, rate: float = 0.15):
    """tokens [L] -> (inputs, labels with -100 outside masked). 80% MASK, 10% random nucleotide, 10% unchanged; never masks N."""
    cand = np.isin(tokens, ACGT_IDS)
    sel = (rng.random(len(tokens)) < rate) & cand
    u = rng.random(len(tokens))
    inp = tokens.copy()
    inp[sel & (u < 0.8)] = MASK_ID
    rnd = sel & (u >= 0.8) & (u < 0.9)
    inp[rnd] = rng.choice(ACGT_IDS, size=int(rnd.sum()))
    lab = np.where(sel, tokens.astype(np.int64), -100)
    return inp, lab


@dataclass
class TargetSource:
    """Binary targets [n_bins, K] for a window; mode true | shift | seq."""
    mode: str
    raster: Raster
    cols: np.ndarray
    data_dir: str
    nb: dict = field(default_factory=dict)
    shifts: dict = field(default_factory=dict)
    seq_spec: dict = field(default_factory=dict)

    def read(self, chrom: str, bin0: int, nbins: int) -> np.ndarray:
        bins = np.arange(bin0, bin0 + nbins)
        if self.mode == "true":
            return self.raster.read(chrom, bins, self.cols)
        if self.mode == "shift":
            return self.raster.read(chrom, bins, self.cols, shifts=self.shifts[chrom])
        if self.mode == "seq":
            sf = np.load(f"{self.data_dir}/seqfeat_{chrom}.npy", mmap_mode="r")
            vals = np.asarray(sf[:, bin0 : bin0 + nbins]).T
            return apply_channels(vals, self.seq_spec)
        raise ValueError(self.mode)


def fit_seq_spec(data_dir: str, prevalence: np.ndarray, seed: int, n_bins_sample: int = 3_000_000) -> dict:
    rng = np.random.default_rng(seed)
    tr = [c for c in AUTOSOMES if c not in HELDOUT]
    per = n_bins_sample // len(tr)
    vals = []
    for c in tr:
        sf = np.load(f"{data_dir}/seqfeat_{c}.npy", mmap_mode="r")
        idx = np.sort(rng.choice(sf.shape[1], per, replace=False))
        vals.append(np.asarray(sf[:, idx]).T)
    return fit_channels(np.concatenate(vals), prevalence, seed)
