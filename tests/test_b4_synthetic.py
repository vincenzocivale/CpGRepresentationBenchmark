import numpy as np
import pandas as pd

from cpg_repr_benchmark.b4.genome import circular_shift_bins, intervals_to_bins, pack_into, unpack
from cpg_repr_benchmark.b4.level0 import circular_shift_rows, fast_auroc, permute_rows
from cpg_repr_benchmark.b4.level1 import mlm_mask, parse_arm, sample_windows, select_tracks
from cpg_repr_benchmark.b4.seqfeat import N_MAPS, apply_channels, fit_channels, moving_average


def test_intervals_pack_roundtrip():
    nb = 50
    cov = [intervals_to_bins([0, 1000], [129, 1100], nb), intervals_to_bins([300], [301], nb)]
    assert cov[0][0] and cov[0][1] and not cov[0][2] and cov[0][7]
    buf = np.zeros((nb, 1), np.uint8)
    for t, c in enumerate(cov):
        pack_into(buf, t, c)
    got = unpack(buf, np.arange(nb), np.array([0, 1]))
    assert np.array_equal(got[:, 0], cov[0]) and np.array_equal(got[:, 1], cov[1])


def test_circular_shift_preserves_marginals():
    rng = np.random.default_rng(0)
    nb = 200
    x = (rng.random(nb) < 0.2).astype(np.uint8)
    buf = np.zeros((nb, 1), np.uint8)
    pack_into(buf, 0, x.astype(bool))
    idx = circular_shift_bins(np.arange(nb), np.array([37]), nb)
    got = unpack(buf, idx, np.array([0]))[:, 0]
    assert got.sum() == x.sum() and not np.array_equal(got, x) and np.array_equal(np.roll(x, 37), got)


def test_row_controls():
    rng = np.random.default_rng(1)
    Y = (rng.random((300, 5)) < 0.3).astype(np.uint8)
    chrom = np.repeat(np.array(["chr1", "chr2", "chr8"]), 100)
    pos = np.tile(np.arange(100), 3)
    S = circular_shift_rows(Y, chrom, pos, 3)
    assert np.array_equal(S.sum(0), Y.sum(0)) and not np.array_equal(S, Y)
    tr = np.flatnonzero(chrom != "chr8")
    P = permute_rows(Y, tr, 4)
    assert np.array_equal(P[chrom == "chr8"], Y[chrom == "chr8"]) and np.array_equal(P[tr].sum(0), Y[tr].sum(0))


def test_seq_channels_match_prevalence():
    rng = np.random.default_rng(2)
    v = rng.normal(size=(5000, N_MAPS)).astype(np.float16)
    prev = rng.uniform(0.02, 0.4, 100)
    spec = fit_channels(v, prev, 5)
    out = apply_channels(v, spec)
    assert out.shape == (5000, 100) and np.abs(out.mean(0) - prev).max() < 0.02


def test_mlm_mask_and_windows():
    tok = np.array([6, 7, 8, 9, 10] * 2000, np.int64)
    _, lab = mlm_mask(tok, np.random.default_rng(0))
    assert (lab[tok == 10] == -100).all() and 0.12 < (lab != -100).mean() * 5 / 4 < 0.18
    w1 = sample_windows(3, 10, {"chr1": 10**6, "chr2": 10**6}, 16384)
    assert w1 == sample_windows(3, 10, {"chr1": 10**6, "chr2": 10**6}, 16384)


def test_arms_and_subsets():
    t = pd.DataFrame({"bit": np.arange(100), "group": ["histone"] * 60 + ["dnase"] * 20 + ["tf"] * 20})
    assert len(select_tracks(t, parse_arm("E_hist"))) == 60
    d = select_tracks(t, parse_arm("E_dose25_d1"), seed=1)
    assert len(d) == 20 and np.array_equal(d, select_tracks(t, parse_arm("E_dose25_d1"), seed=1))
    assert not parse_arm("A").lam_on


def test_auroc():
    s = np.array([[0.1], [0.4], [0.35], [0.8]]); y = np.array([[0], [0], [1], [1]])
    assert abs(fast_auroc(s, y)[0] - 0.75) < 1e-9
    assert moving_average(np.arange(10.0), 3).shape == (10,)
