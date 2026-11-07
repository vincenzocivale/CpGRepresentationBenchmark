"""Synthetic invariants for scripts/run_b8_downstream.py (no biological data)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("b8", Path(__file__).resolve().parents[1] / "scripts" / "run_b8_downstream.py")
b8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b8)


def test_context_s2_counts_and_exclusion():
    k = np.arange(100, 164)
    for m in (0.5, 0.7, 0.9):
        ctx, kobs = b8.make_context(b8.mask_rng(3, m, 0, "S2"), 5000, k, m, "S2")
        assert len(ctx) == b8.n_obs_for(m) == len(np.unique(ctx))
        assert kobs.sum() == round((1 - m) * len(k))
        assert set(ctx[np.isin(ctx, k)]) == set(k[kobs])


def test_context_s1_no_clock_sites_and_pairing():
    k = np.arange(10, 40)
    a, ka = b8.make_context(b8.mask_rng(1, 0.7, 2, "S1"), 3000, k, 0.7, "S1")
    b, _ = b8.make_context(b8.mask_rng(1, 0.7, 2, "S1"), 3000, k, 0.7, "S1")
    assert not ka.any() and not np.isin(a, k).any() and np.array_equal(a, b)


def test_antitrafo_continuous_and_completed_profile():
    assert np.isclose(b8.horvath_antitrafo(np.array([-1e-9]))[0], b8.horvath_antitrafo(np.array([1e-9]))[0], atol=1e-6)
    true, pred, obs = np.ones((2, 3)), np.zeros((2, 3)), np.array([[1, 0, 1], [0, 0, 1]], bool)
    assert b8.completed_profile(true, pred, obs).tolist() == [[1, 0, 1], [0, 0, 1]]


def test_affine_and_pearson_and_boot():
    x = np.linspace(0, 1, 50)
    a, bb = b8.fit_affine(x, 3 + 2 * x)
    assert np.isclose(a, 3) and np.isclose(bb, 2)
    assert np.isclose(b8.pearson_rows(x, 2 * x + 1), 1.0)
    p, lo, hi = b8.boot_ci(lambda i: x[i].mean(), 50, 200, 1)
    assert lo <= p <= hi
