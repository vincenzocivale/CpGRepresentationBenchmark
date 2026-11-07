import numpy as np
from cpg_repr_benchmark import mean_beta_decodability as M


def test_probe_recovers_linear_signal_and_bootstrap():
    rng = np.random.default_rng(0)
    chroms = np.repeat(np.array(M.CHROMS), 60)
    X = rng.normal(size=(len(chroms), 8)).astype(np.float32)
    y = X[:, 0] * 0.5 + rng.normal(size=len(chroms)) * 0.1
    fold = M.folds_for(chroms)
    pred, _ = M.probe_arm(X, y, fold)
    res, reps = M.summarize(y, pred, chroms)
    assert res["r2"] > 0.9 and res["r2_ci_lo"] < res["r2"] < res["r2_ci_hi"] + 1e-9
    assert abs(res["pearson"] - np.corrcoef(y, pred)[0, 1]) < 1e-9


def test_align_by_cpg_idx(tmp_path):
    p = tmp_path / "t.npz"
    np.savez(p, cpg_idx=np.array([30, 10, 20]), mean=np.array([3., 1., 2.]))
    assert M.align_target(p, np.array([10, 20, 30])).tolist() == [1., 2., 3.]
