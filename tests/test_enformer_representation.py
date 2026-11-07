import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from pyfaidx import Fasta

from cpg_repr_benchmark.representations import enformer as E
from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore, inspect_representation_h5

L = 400_000


@pytest.fixture(scope="module")
def fasta(tmp_path_factory):
    d = tmp_path_factory.mktemp("fa")
    rng = np.random.default_rng(1)
    seq = rng.choice(list("ACGT"), L)
    seq[seq == "C"] = "A"  # no accidental CG; plant CpGs explicitly
    seqs = {"chr1": seq.copy(), "chr2": seq[:50_000].copy()}
    for c in seqs:
        for p in (30_000, 100_001, 250_000, 49_000, 20):  # 0-based C positions
            if p + 1 < len(seqs[c]):
                seqs[c][p], seqs[c][p + 1] = "C", "G"
    path = d / "t.fa"
    path.write_text("".join(f">{c}\n{''.join(s)}\n" for c, s in seqs.items()))
    return Fasta(str(path), as_raw=True, sequence_always_upper=True)


def table():
    pos1 = [30_001, 100_002, 250_001, 49_001, 21]  # 1-based
    return pd.DataFrame({"cpg_idx": [7, 3, 9, 4, 1], "chr": ["chr1", "chr1", "chr1", "chr2", "chr2"][:5], "pos": pos1})


def run(fasta, tmp, tbl=None, name="a"):
    cfg = dict(output_latent=tmp / f"{name}_l.h5", output_functional=tmp / f"{name}_f.h5", model=E.dummy_model(), batch_windows=2)
    return cfg, E.extract_locus_representation(table() if tbl is None else tbl, fasta, cfg)


def test_coordinate_centering_rule():
    pos = np.array([1, 128, 129, 80_000, 81_920, 81_921, 5_000_000])
    b = E.cpg_bin(pos)
    assert b[:3].tolist() == [0, 0, 1]
    j = E.output_bin_index(pos)
    assert j.min() >= E.EDGE_BINS and j.max() < E.N_OUT_BINS - E.EDGE_BINS
    # the read bin's genome position equals the cpg bin: window start + (320 + j) * 128 bins
    for p, jj in zip(pos, j):
        t = int(E.tile_of(np.array([p]))[0])
        assert (E.window_start(t) + (E.TILE_OFFSET_BINS + jj) * E.BIN) // E.BIN == E.cpg_bin(np.array([p]))[0]
    assert E.centered_window_start(10_000) % E.BIN == 0
    assert E.window_start(0) == -128 * 448


def test_padding_and_missing_handling(fasta):
    idx, npad = E.fetch_window(fasta, "chr2", E.window_start(0))
    assert idx.shape == (E.SEQ_LEN,) and npad > 0 and (idx[:57_344] == 4).all() and (idx[-1] == 4) and (idx[57_344] != 4)
    bad = table()
    bad.loc[0, "pos"] = np.nan
    with pytest.raises(ValueError):
        E.prepare_table(bad)
    dup = table()
    dup.loc[1, "cpg_idx"] = 7
    with pytest.raises(ValueError):
        E.prepare_table(dup)


def test_end_to_end_dim_determinism_roundtrip_adapter(fasta, tmp_path):
    cfg, s1 = run(fasta, tmp_path, name="a")
    _, s2 = run(fasta, tmp_path, name="b")
    assert s1["sha256_latent"] != "" and s1["n_motif_mismatch"] == 0 and s1["n_missing"] == 0
    assert s1["n_windows_with_padding"] >= 1  # chr2 is shorter than a window
    with h5py.File(cfg["output_latent"]) as a, h5py.File(tmp_path / "b_l.h5") as b:
        assert a["embedding"].shape == (5, E.LATENT_DIM) and a["embedding"].dtype == np.float16
        assert np.array_equal(a["embedding"][:], b["embedding"][:])  # determinism
        assert np.isfinite(a["embedding"][:].astype(np.float32)).all()
        for k in ("genome_build", "source", "context_length", "pooling_rule", "orientation", "dtype", "native_dim", "extraction_mode", "n_missing"):
            assert k in a.attrs
        assert a.attrs["genome_build"] == "GRCh38" and a.attrs["native_dim"] == E.LATENT_DIM
        assert a["chromosome"].shape == (5,) and a["coordinate"].shape == (5,)
        ids = a["cpg_idx"][:]
    with h5py.File(cfg["output_functional"]) as f:
        assert f["embedding"].shape == (5, E.N_TRACKS) and (f["embedding"][:] >= 0).all()  # softplus
    side = json.loads(Path(str(cfg["output_latent"]) + ".json").read_text())
    assert len(side["sha256"]) == 64
    # benchmark adapter
    got, dim, ik, ek = inspect_representation_h5(Path(cfg["output_latent"]))
    assert dim == E.LATENT_DIM and (ik, ek) == ("cpg_idx", "embedding") and sorted(got) == [1, 3, 4, 7, 9]
    st = HDF5RepresentationStore(Path(cfg["output_latent"]), np.array([9, 3, 12345], np.int64))
    assert st.coverage_mask.tolist() == [True, True, False]
    st.close()
    # overwrite protection
    with pytest.raises(FileExistsError):
        run(fasta, tmp_path, name="a")


def test_reference_motif_mismatch_aborts(fasta, tmp_path):
    bad = table()
    bad["pos"] = bad["pos"] + 5  # shifted coordinates (wrong build/offset)
    with pytest.raises(RuntimeError, match="coordinate audit"):
        run(fasta, tmp_path, tbl=bad, name="bad")


def test_no_label_dependency_and_cache_independent_of_other_loci(fasta, tmp_path):
    import inspect
    src = inspect.getsource(E)
    assert "methyl" not in src.lower().replace("methylation objective", "")
    # a locus' vector does not depend on which other loci are extracted (no cross-locus fitting)
    cfg, _ = run(fasta, tmp_path, name="full")
    sub = table().iloc[[2]]
    cfg2, _ = run(fasta, tmp_path, tbl=sub, name="sub")
    with h5py.File(cfg["output_latent"]) as a, h5py.File(cfg2["output_latent"]) as b:
        i = list(a["cpg_idx"][:]).index(9)
        assert np.array_equal(a["embedding"][i], b["embedding"][0])
