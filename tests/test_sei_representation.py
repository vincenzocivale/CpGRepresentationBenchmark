"""Sei extraction invariants with a tiny stand-in network and an in-memory genome (no weights, no real FASTA)."""
import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from cpg_repr_benchmark.representations import sei
from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore, validate_canonical_h5

D_LAT, D_OUT = 8, 5


class FakeFasta:
    def __init__(self, seqs):
        self.seqs = seqs

    def keys(self):
        return self.seqs.keys()

    def __getitem__(self, k):
        return self.seqs[k]


def make_genome(length=9000, cg_pos1=(3000, 5000, 20, 8990), seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for c in ("chr1", "chr2"):
        s = np.array(list("ACGT"))[rng.integers(0, 4, length)]
        for p in cg_pos1:
            s[p - 1], s[p] = "C", "G"  # registry pos is the 1-based C
        out[c] = "".join(s)
    return out


class Tiny(nn.Module):
    """spline_tr -> (B, 2, 4) flatten = D_LAT; head sigmoid(linear). Strand-asymmetric on purpose."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.spline_tr = nn.Sequential(nn.Conv1d(4, 2, 1))
        self.head = nn.Linear(D_LAT, D_OUT)

    def forward(self, x):
        z = self.spline_tr(self.pool(x * torch.arange(1, 5, device=x.device)[None, :, None]))
        return torch.sigmoid(self.head(z.reshape(len(x), -1)))


def table(positions, chrom="chr1"):
    return pd.DataFrame({"cpg_idx": np.arange(100, 100 + len(positions)), "chr": chrom, "pos": positions})


def run(tmp_path, tab, genome, modes=("latent_native", "functional_native"), **kw):
    dims = {"latent_native": D_LAT, "functional_native": D_OUT, "functional_forward": D_OUT}
    runner = sei.SeiRunner(Tiny().eval(), "cpu")
    cfg = sei.ExtractConfig(outputs={m: {"path": str(tmp_path / f"{m}.h5"), "dim": dims[m]} for m in modes},
                            batch_size=3, checkpoint="fake", checkpoint_sha256="0" * 64, runner=runner, log=lambda *a: None, **kw)
    return sei.extract_locus_representation(tab, FakeFasta(genome), cfg), tmp_path


def test_coordinate_centering_and_offbyone():
    g = make_genome()
    fa = FakeFasta(g)
    seq, pl, pr = sei.fetch_window(fa, "chr1", 3000)
    assert len(seq) == 4096 and (pl, pr) == (0, 0)
    assert seq[sei.HALF:sei.HALF + 2] == "CG"  # cytosine at index 2048
    assert sei.window_bounds(3000) == (3000 - 1 - 2048, 3000 - 1 + 2048)
    assert seq == g["chr1"][3000 - 1 - 2048:3000 - 1 + 2048]


def test_edge_padding_deterministic_counts():
    fa = FakeFasta(make_genome())
    seq, pl, pr = sei.fetch_window(fa, "chr1", 20)
    assert pl == 2048 - 19 and pr == 0 and seq[:pl] == "N" * pl and seq[sei.HALF:sei.HALF + 2] == "CG"
    seq, pl, pr = sei.fetch_window(fa, "chr1", 8990)
    assert pl == 0 and pr == 8990 - 1 + 2048 - 9000 and seq.endswith("N" * pr)


def test_one_hot_and_revcomp():
    x = sei.one_hot(["ACGTN" + "A" * 3])
    assert x.shape == (1, 4, 8)
    assert x[0, :, 0].tolist() == [1, 0, 0, 0] and x[0, :, 3].tolist() == [0, 0, 0, 1] and np.allclose(x[0, :, 4], 0.25)
    rc = sei.revcomp(torch.from_numpy(x))[0]
    assert rc[:, 0].tolist() == [0, 0, 0, 1]  # last A -> T
    assert torch.equal(sei.revcomp(sei.revcomp(torch.from_numpy(x))), torch.from_numpy(x))


def test_determinism_dims_and_no_nan(tmp_path):
    g, tab = make_genome(), table([3000, 5000, 20, 8990])
    r1, _ = run(tmp_path / "a", tab, g)
    r2, _ = run(tmp_path / "b", tab, g)
    for m, d in (("latent_native", D_LAT), ("functional_native", D_OUT)):
        a = h5py.File(tmp_path / "a" / f"{m}.h5")["embedding"][:]
        b = h5py.File(tmp_path / "b" / f"{m}.h5")["embedding"][:]
        assert a.shape == (4, d) and a.dtype == np.float16 and np.array_equal(a, b) and np.isfinite(a.astype(np.float32)).all()
    assert r1 == r2 and r1["n_edge_padded"] == 2 and r1["n_missing"] == 0


def test_functional_is_strand_mean_latent_is_forward(tmp_path):
    g, tab = make_genome(), table([3000])
    run(tmp_path, tab, g, modes=("latent_native", "functional_native", "functional_forward"))
    m = Tiny().eval()
    x = torch.from_numpy(sei.one_hot([sei.fetch_window(FakeFasta(g), "chr1", 3000)[0]]))
    with torch.no_grad():
        want_mean = ((m(x) + m(sei.revcomp(x))) / 2).numpy()
        want_fwd = m(x).numpy()
    got_mean = h5py.File(tmp_path / "functional_native.h5")["embedding"][:].astype(np.float32)
    got_fwd = h5py.File(tmp_path / "functional_forward.h5")["embedding"][:].astype(np.float32)
    np.testing.assert_allclose(got_mean, want_mean, atol=2e-3)
    np.testing.assert_allclose(got_fwd, want_fwd, atol=2e-3)
    assert not np.allclose(got_mean, got_fwd, atol=1e-5)


def test_missing_locus_handling(tmp_path):
    g = make_genome()
    tab = pd.concat([table([3000, 5000]), pd.DataFrame({"cpg_idx": [900], "chr": ["chrZ"], "pos": [10]})], ignore_index=True)
    with pytest.raises(ValueError, match="absent from the FASTA"):
        run(tmp_path / "e", tab, g)
    rep, _ = run(tmp_path / "s", tab, g, on_missing="skip")
    assert rep["n_missing"] == 1 and rep["n_loci_input"] == 3 and rep["n_loci_embedded"] == 2 and rep["missing_cpg_idx_head"] == [900]


def test_coordinate_mismatch_aborts(tmp_path):
    with pytest.raises(AssertionError, match="coordinate mismatch"):
        run(tmp_path, table([3001]), make_genome())  # one base off: not a CpG cytosine


def test_metadata_cache_roundtrip_and_adapter(tmp_path):
    g, tab = make_genome(), table([3000, 5000, 20, 8990])
    rep, _ = run(tmp_path, tab, g)
    p = tmp_path / "functional_native.h5"
    ids, dim = validate_canonical_h5(p)
    assert dim == D_OUT and len(ids) == 4 and sorted(ids) == list(range(100, 104))
    side = json.loads((tmp_path / "functional_native.h5.json").read_text())
    for k in ("genome_build", "native_dim", "extraction_mode", "checkpoint", "checkpoint_sha256", "source", "context_length",
              "pooling_rule", "orientation", "dtype", "n_missing", "sha256", "coordinate_convention"):
        assert k in side
    assert side["genome_build"] == "GRCh38" and side["context_length"] == 4096 and side["sha256"] == sei.file_sha256(p)
    with h5py.File(p) as h:
        assert h.attrs["genome_build"] == "GRCh38"
        assert [c.decode() for c in h["chrom"][:]] == ["chr1"] * 4 and sorted(h["pos"][:]) == [20, 3000, 5000, 8990]
        e = h["embedding"][:]
    store = HDF5RepresentationStore(p, np.array([103, 100, 101, 102]))
    assert store.coverage_mask.all()
    order = np.argsort(np.argsort([3000, 5000, 20, 8990]))  # store is sorted by (chr, pos)
    got = store.get_by_matrix_columns(np.arange(4))
    row = {int(i): e[j].astype(np.float32) for j, i in enumerate(h5py.File(p)["cpg_idx"][:])}
    np.testing.assert_array_equal(got[1], row[100])
    assert order is not None


def test_no_label_dependency(tmp_path):
    g = make_genome()
    t1 = table([3000, 5000])
    t2 = t1.assign(methylation=[0.1, 0.9], beta_mean=0.5, label=1)
    run(tmp_path / "a", t1, g)
    run(tmp_path / "b", t2, g)
    for m in ("latent_native", "functional_native"):
        assert np.array_equal(h5py.File(tmp_path / "a" / f"{m}.h5")["embedding"][:], h5py.File(tmp_path / "b" / f"{m}.h5")["embedding"][:])


def test_ten_locus_end_to_end(tmp_path):
    pos = [3000, 5000, 20, 8990] * 3
    tab = table(pos[:10])
    tab["chr"] = ["chr1", "chr2"] * 5
    tab["pos"] = (pos * 2)[:10]
    rep, _ = run(tmp_path, tab, make_genome())
    assert rep["n_loci_embedded"] == 10 and rep["n_ref_mismatch"] == 0 and rep["n_nonfinite"] == 0
    with h5py.File(tmp_path / "latent_native.h5") as h:
        assert h["embedding"].shape == (10, D_LAT)


def test_official_dims():
    assert sei.WINDOW == 4096 and sei.N_FEATURES == 21907 and sei.LATENT_DIM == 15360
