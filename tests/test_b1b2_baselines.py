from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from cpg_repr_benchmark.models.model import MaskedMethylomeReconstructor
from cpg_repr_benchmark.representations import baselines as B
from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore


def test_store_roundtrip_canonical(tmp_path):
    ids = np.array([5, 9, 11, 40], dtype=np.int64)
    info = B.write_store(tmp_path / "s.h5", ids, B.gaussian_embedding(4, 8, 1), {"name": "x"})
    assert info["dim"] == 8 and len(info["sha256"]) == 64
    store = HDF5RepresentationStore(tmp_path / "s.h5", np.array([40, 5, 11, 9]))
    assert store.dim == 8 and store.coverage_mask.all()
    with h5py.File(tmp_path / "s.h5") as h:
        assert h["cpg_idx"].dtype == np.int64 and h["embedding"].dtype == np.float16


def test_gaussian_deterministic_and_dim_specific():
    a, b = B.gaussian_embedding(50, 16, 3), B.gaussian_embedding(50, 16, 3)
    assert np.array_equal(a, b) and not np.array_equal(a, B.gaussian_embedding(50, 16, 4))
    assert abs(float(a.astype(np.float32).std()) - 1) < 0.15


def test_constant_has_no_locus_information():
    e = B.constant_embedding(np.arange(7))
    assert e.shape == (7, 1) and np.all(e == e[0])


def test_lookup_index_exact_and_adapter_is_free_per_locus():
    idx = B.lookup_index_embedding(np.arange(1000, 1000 + 300_000, dtype=np.int64))
    assert idx[-1, 0] == 299_999 and len(np.unique(idx)) == len(idx)
    model = MaskedMethylomeReconstructor(raw_locus_dim=1, locus_latent_dim=16, token_dim=16, patient_dim=16, hidden_dim=32)
    B.apply_locus_adapter_hook(model, {"locus_adapter": {"type": "lookup", "n_rows": 10}})
    x = torch.tensor([[[0.0], [1.0], [1.0]]])
    out = model.locus_adapter(x)
    assert out.shape == (1, 3, 16) and torch.allclose(out[0, 1], out[0, 2]) and not torch.allclose(out[0, 0], out[0, 1])
    out.sum().backward()
    assert model.locus_adapter.table.weight.grad[[0, 1]].abs().sum() > 0 and model.locus_adapter.table.weight.grad[5:].abs().sum() == 0


def test_hook_default_is_noop():
    model = MaskedMethylomeReconstructor(raw_locus_dim=4, locus_latent_dim=16, token_dim=16, patient_dim=16, hidden_dim=32)
    adapter = model.locus_adapter
    assert B.apply_locus_adapter_hook(model, {"name": "x"}).locus_adapter is adapter
    with pytest.raises(ValueError):
        B.apply_locus_adapter_hook(model, {"locus_adapter": {"type": "nope"}})


def test_untrained_model_equals_prior():
    model = MaskedMethylomeReconstructor(raw_locus_dim=1, locus_latent_dim=16, token_dim=16, patient_dim=16, hidden_dim=32)
    B.apply_locus_adapter_hook(model, {"locus_adapter": {"type": "lookup", "n_rows": 10}})
    locus = torch.arange(6.0).reshape(1, 6, 1)
    prior = torch.randn(1, 3)
    pred, _ = model(locus[:, :3], torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool), locus[:, 3:], prior)
    assert torch.allclose(pred, torch.sigmoid(prior))


def test_kmer_frequencies():
    f = B.kmer_frequencies(["ACGTACGT", "NNNNNNNN", "AAAAA"], 2)
    assert f.shape == (3, 16)
    assert abs(f[0].sum() - 1) < 1e-6 and f[0, 1] == pytest.approx(2 / 7)  # AC twice of 7
    assert f[1].sum() == 0 and f[2, 0] == pytest.approx(1.0)  # AA


def test_annotation_embedding_one_hot_and_zscore():
    ids = np.array([3, 1, 2])
    cov = pd.DataFrame({"context": ["island", "shore", "open_sea"], "tss_dist": [1.0, 2.0, 3.0], "gc_content": [0.4, 0.5, 0.6],
                        "cpg_density": [1.0, 2.0, 3.0], "cpg_density_hg38": [1.0, 3.0, 7.0], "probe_type": [None] * 3},
                       index=pd.Index([1, 2, 3], name="cpg_idx"))
    gene = np.eye(4, dtype=np.float32)[[0, 1, 3]]
    e = B.annotation_embedding(ids, cov, gene)
    assert e.shape == (3, 12) and e[:, :4].sum() == 3 and np.allclose(e[:, 8:].mean(0), 0, atol=1e-6)
    assert e[0, 3] == 1 and e[0, 4] == 1  # cpg_idx 3 -> open_sea, gene class 0
    with pytest.raises(ValueError):
        B.annotation_embedding(np.array([99]), cov, gene[:1])


def test_random_projection_and_pca_train_only():
    rng = np.random.default_rng(0)
    X = (rng.standard_normal((400, 3)) @ rng.standard_normal((3, 20))).astype(np.float32)  # rank 3
    rp = B.random_projection(X, 8, 1)
    assert rp.shape == (400, 8) and np.array_equal(rp, B.random_projection(X, 8, 1))
    fit = np.arange(0, 400, 2)
    mean, V, ev = B.pca_fit(X, fit, 5)
    assert np.allclose(mean, X[fit].mean(0), atol=1e-4) and ev[3:].max() < 1e-4 * ev[0]
    Z = B.pca_transform(X, mean, V)
    assert Z.shape == (400, 5) and np.allclose(Z[fit].mean(0), 0, atol=1e-3)
    # leakage check: changing held-out rows must not change the fit
    X2 = X.copy()
    X2[1::2] += 100
    mean2, V2, _ = B.pca_fit(X2, fit, 5)
    assert np.allclose(mean, mean2) and np.allclose(np.abs(V), np.abs(V2), atol=1e-5)
    with pytest.raises(ValueError):
        B.pca_fit(X, fit, 21)
