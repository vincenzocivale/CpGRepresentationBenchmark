"""B4: non-functional, sequence-derived target channels (control D / l0_seq).

Base features per 128-bp bin: GC fraction, CpG dinucleotide density, RepeatMasker coverage (all, LINE, SINE, LTR), log10 distance to
nearest GENCODE TSS. Each is smoothed (centred moving average) at 9 scales, giving 63 feature maps. Binary channel c is
``sign_c * map[combo_c] > thr_c`` with thr chosen so that the channel's prevalence on the fitting set matches the prevalence of real
track c (same number of channels, sparsity and spatial autocorrelation as the functional targets, but no functional information).
Conservation is deliberately NOT used.
"""
from __future__ import annotations

import numpy as np

FEATURES = ("gc", "cpg", "rep_all", "rep_line", "rep_sine", "rep_ltr", "tss_logdist")
SCALES = (1, 2, 4, 8, 16, 32, 64, 128, 256)  # bins of 128 bp
N_MAPS = len(FEATURES) * len(SCALES)


def moving_average(x: np.ndarray, s: int) -> np.ndarray:
    """Centred moving average over s bins (edges use the available bins). x [n] -> float32 [n]."""
    if s <= 1:
        return x.astype(np.float32)
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    n = len(x)
    i = np.arange(n)
    lo = np.clip(i - s // 2, 0, n)
    hi = np.clip(i - s // 2 + s, 0, n)
    return ((c[hi] - c[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def smooth_maps(base: np.ndarray) -> np.ndarray:
    """base [F, nb] -> float16 [F*len(SCALES), nb]; map index = f * len(SCALES) + scale_idx."""
    out = np.empty((base.shape[0] * len(SCALES), base.shape[1]), np.float16)
    for f in range(base.shape[0]):
        for k, s in enumerate(SCALES):
            out[f * len(SCALES) + k] = moving_average(base[f], s)
    return out


def fit_channels(values: np.ndarray, prevalence: np.ndarray, seed: int) -> dict:
    """values [N, N_MAPS] (fit set); prevalence [K] target prevalences -> spec {combo, sign, thr, achieved}."""
    rng = np.random.default_rng(seed)
    K = len(prevalence)
    combo = rng.permutation(np.arange(K) % N_MAPS)
    sign = rng.choice([-1.0, 1.0], size=K)
    thr = np.empty(K, np.float64)
    ach = np.empty(K, np.float64)
    v = values.astype(np.float32)
    for m in range(N_MAPS):
        for sg in (-1.0, 1.0):
            idx = np.flatnonzero((combo == m) & (sign == sg))
            if not len(idx):
                continue
            x = np.sort(sg * v[:, m])
            for k in idx:
                q = float(np.clip(1.0 - prevalence[k], 0.0, 1.0))
                thr[k] = x[min(int(np.floor(q * len(x))), len(x) - 1)]
            for k in idx:
                ach[k] = (x > thr[k]).mean()
    return {"combo": combo.astype(np.int64), "sign": sign, "thr": thr, "achieved": ach}


def apply_channels(values: np.ndarray, spec: dict, cols=None) -> np.ndarray:
    """values [n, N_MAPS] -> uint8 [n, K'] (K' = len(cols) or K)."""
    sel = np.arange(len(spec["combo"])) if cols is None else np.asarray(cols)
    v = values[:, spec["combo"][sel]].astype(np.float32) * spec["sign"][sel][None, :]
    return (v > spec["thr"][sel][None, :]).astype(np.uint8)
