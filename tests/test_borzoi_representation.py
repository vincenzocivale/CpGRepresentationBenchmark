"""Borzoi extractor invariants (synthetic genome + dummy runner; a real-weights 10-locus test runs only if CUDA + cached weights)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from cpg_repr_benchmark.representations import borzoi as B
from cpg_repr_benchmark.representations.hdf5_store import inspect_representation_h5

LD, NT = 8, 5


class FakeFasta(dict):
    """dict chrom -> str; supports len(fa[c]) and fa[c][a:b]."""


def make_fasta(n=1_500_000, seed=0):
    rng = np.random.default_rng(seed)
    return FakeFasta({c: "".join(rng.choice(list("ACGT"), n)) for c in ("chr1", "chr2")})


class DummyRunner:
    """Deterministic, label-free: features are a function of the input window only (mean one-hot in the target bin)."""
    latent_dim, n_tracks = LD, NT
    metadata = {"checkpoints": ["dummy"], "borzoi_pytorch": "none"}

    def __call__(self, onehot, bins):
        lat, fun = [], []
        for x, b in zip(onehot, bins):
            binmean = x[:, B.CROP_BP:B.CROP_BP + B.OUT_BP].reshape(4, B.OUT_BINS, B.BIN_BP).mean(-1)[:, b].T  # [n,4]
            lat.append(np.tile(binmean, (1, LD // 4)).astype(np.float32))
            fun.append(np.tile(binmean.sum(1, keepdims=True), (1, NT)).astype(np.float32) + 1.0)
        return lat, fun


def table(fa, n=40, seed=1, chroms=("chr1", "chr2")):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        c = chroms[i % len(chroms)]
        rows.append((1000 + i, c, int(rng.integers(1, len(fa[c]) + 1))))
    return pd.DataFrame(rows, columns=["cpg_idx", "chr", "pos"])


def cfg(tmp, **kw):
    return B.BorzoiExtractConfig(latent_path=tmp / "lat.h5", functional_path=tmp / "fun.h5", log=lambda s: None, resume=False, **kw)


def test_geometry_centering():
    core = B.DEFAULT_CORE
    for pos0 in (0, 5, core - 1, core, 10 * core + 77, 123_456_789):
        k = int(B.tile_of(pos0))
        s = B.window_start(k)
        j = int(B.local_bin(pos0, k))
        assert 0 <= j < B.OUT_BINS
        assert s + B.CROP_BP + j * 32 <= pos0 < s + B.CROP_BP + (j + 1) * 32
        assert B.CROP_BP + (B.OUT_BP - core) // 2 <= pos0 - s < B.SEQ_LEN - B.CROP_BP - (B.OUT_BP - core) // 2
        assert int(B.global_bin(pos0)) == pos0 // 32
    assert B.SEQ_LEN == 524_288 and B.OUT_BP == 196_608 and B.CROP_BP == 163_840


def test_one_hot_padding_and_n():
    fa = FakeFasta({"chr1": "ACGTN" * 10})
    x = B.one_hot_window(fa, "chr1", -3, 60)
    assert x.shape == (4, 60) and x[:, :3].sum() == 0 and x[:, 53:].sum() == 0
    assert x[:, 3].tolist() == [1, 0, 0, 0] and x[:, 7].sum() == 0  # A, N


def test_output_dim_roundtrip_and_hdf5_adapter(tmp_path):
    fa = make_fasta()
    t = table(fa)
    res = B.extract_locus_representation(t, fa, cfg(tmp_path), DummyRunner())
    assert res["n_loci"] == 40 and res["n_missing"] == 0
    ids, dim, id_key, emb_key = inspect_representation_h5(tmp_path / "lat.h5")
    assert dim == LD and (id_key, emb_key) == ("cpg_idx", "embedding") and set(ids) == set(t.cpg_idx)
    with h5py.File(tmp_path / "fun.h5") as h:
        assert h["embedding"].shape == (40, NT) and h["embedding"].dtype == np.float16 and h["cpg_idx"].dtype == np.int64
        assert np.isfinite(h["embedding"][:]).all()
        for k in ("genome_build", "native_dim", "extraction_mode", "context_length", "pooling_rule", "orientation", "ensemble_policy",
                  "dtype", "missing_count", "source", "checkpoints"):
            assert k in h.attrs, k
        assert h.attrs["genome_build"] == "GRCh38"
    side = json.loads((tmp_path / "fun.h5.json").read_text())
    assert side["sha256"] == B.file_sha256(tmp_path / "fun.h5") and side["context_length"] == 524_288
    # round trip: stored row == recomputed row for a specific CpG
    r = t.iloc[3]
    p0 = r.pos - 1
    k = int(B.tile_of(p0))
    lat, _ = DummyRunner()(B.one_hot_window(fa, r.chr, B.window_start(k))[None], [B.local_bin(np.array([p0]), k)])
    with h5py.File(tmp_path / "lat.h5") as h:
        row = int(np.where(h["cpg_idx"][:] == r.cpg_idx)[0][0])
        np.testing.assert_allclose(h["embedding"][row], lat[0][0].astype(np.float16), atol=1e-3)


def test_determinism_and_order_independence(tmp_path):
    fa = make_fasta()
    t = table(fa)
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    B.extract_locus_representation(t, fa, cfg(tmp_path / "a"), DummyRunner())
    B.extract_locus_representation(t.sample(frac=1, random_state=3), fa, cfg(tmp_path / "b"), DummyRunner())
    assert B.file_sha256(tmp_path / "a" / "lat.h5") != ""
    for n in ("lat.h5", "fun.h5"):
        with h5py.File(tmp_path / "a" / n) as a, h5py.File(tmp_path / "b" / n) as b:
            np.testing.assert_array_equal(a["cpg_idx"][:], b["cpg_idx"][:])
            np.testing.assert_array_equal(a["embedding"][:], b["embedding"][:])


def test_missing_locus_handling(tmp_path):
    fa = make_fasta(300_000)
    t = table(fa, 10)
    t.loc[2, "chr"] = "chrZ"
    t.loc[5, "pos"] = len(fa["chr1"]) + 50
    with pytest.raises(ValueError, match="outside the reference"):
        B.extract_locus_representation(t, fa, cfg(tmp_path), DummyRunner())
    res = B.extract_locus_representation(t, fa, cfg(tmp_path, on_missing="skip"), DummyRunner())
    assert res["n_missing"] == 2 and res["n_loci"] == 8
    assert json.loads((tmp_path / "lat.h5.json").read_text())["missing_count"] == 2


def test_chromosome_edge_npad_counted(tmp_path):
    fa = make_fasta(400_000)
    t = pd.DataFrame({"cpg_idx": [1, 2], "chr": ["chr1", "chr1"], "pos": [10, 200_000]})
    res = B.extract_locus_representation(t, fa, cfg(tmp_path), DummyRunner())
    assert res["n_loci_window_overlaps_chrom_edge_Npad"] == 2 and res["n_loci_within_163840bp_of_chrom_end"] >= 1


def test_nan_aborts(tmp_path):
    fa = make_fasta(300_000)

    class Bad(DummyRunner):
        def __call__(self, onehot, bins):
            lat, fun = super().__call__(onehot, bins)
            lat[0][0, 0] = np.nan
            return lat, fun
    with pytest.raises(FloatingPointError):
        B.extract_locus_representation(table(fa, 5), fa, cfg(tmp_path), Bad())


def test_no_label_dependency():
    import inspect
    src = inspect.getsource(B).lower()
    for bad in ("methylation", "beta_value", "patient_id", "h5py.file(methylation"):
        assert bad not in src.replace("nothing here reads patient data or methylation.", "")


def test_bin_sharing_count(tmp_path):
    fa = make_fasta(300_000)
    t = pd.DataFrame({"cpg_idx": [1, 2, 3], "chr": ["chr1"] * 3, "pos": [101, 105, 5000]})  # pos0 100,104 -> same bin 3
    res = B.extract_locus_representation(t, fa, cfg(tmp_path), DummyRunner())
    assert res["n_loci_sharing_32bp_bin"] == 2


REG = Path("data/cpg/registries/array_cpg_map.parquet")
FA = Path("/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta")


def _real_ready():
    try:
        import torch
        from huggingface_hub import try_to_load_from_cache
        return (torch.cuda.is_available() and FA.exists() and REG.exists() and os.environ.get("BORZOI_REAL_TEST") == "1"
                and try_to_load_from_cache("johahi/borzoi-replicate-0", "model.safetensors") is not None)
    except Exception:
        return False


@pytest.mark.skipif(not _real_ready(), reason="set BORZOI_REAL_TEST=1 with CUDA + cached Borzoi weights")
def test_real_model_ten_loci(tmp_path):
    reg = pd.read_parquet(REG, columns=["cpg_idx", "chr", "pos"]).sample(10, random_state=0)
    c = B.BorzoiExtractConfig(latent_path=tmp_path / "l.h5", functional_path=tmp_path / "f.h5", replicates=(0,), log=lambda s: None, resume=False)
    res = B.extract_locus_representation(reg, str(FA), c)
    with h5py.File(tmp_path / "l.h5") as h, h5py.File(tmp_path / "f.h5") as g:
        assert h["embedding"].shape == (10, 1920) and g["embedding"].shape == (10, 7611)
        assert np.isfinite(h["embedding"][:].astype(np.float32)).all() and (g["embedding"][:] >= 0).all()
    assert res["n_missing"] == 0
