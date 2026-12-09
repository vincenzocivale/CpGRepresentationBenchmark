import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from pyfaidx import Fasta

from cpg_repr_benchmark.representations import ntv3_post as N
from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore, inspect_representation_h5

L = 400_000
W = 8192  # small window for speed (margin 2560)


@pytest.fixture(scope="module")
def fasta(tmp_path_factory):
    d = tmp_path_factory.mktemp("fa")
    rng = np.random.default_rng(1)
    seq = rng.choice(list("ACGT"), L)
    seq[seq == "C"] = "A"
    seqs = {"chr1": seq.copy(), "chr2": seq[:5_000].copy()}
    for c in seqs:
        for p in (30_000, 100_001, 250_000, 4_900, 20, 30_500):
            if p + 1 < len(seqs[c]):
                seqs[c][p], seqs[c][p + 1] = "C", "G"
    path = d / "t.fa"
    path.write_text("".join(f">{c}\n{''.join(s)}\n" for c, s in seqs.items()))
    return Fasta(str(path), as_raw=True, sequence_always_upper=True)


def table():
    return pd.DataFrame({"cpg_idx": [7, 3, 9, 4, 1, 5], "chr": ["chr1", "chr1", "chr1", "chr2", "chr2", "chr1"],
                         "pos": [30_001, 100_002, 250_001, 4_901, 21, 30_501]})


def run(fasta, tmp, tbl=None, name="a", variant="post", window=W):
    cfg = dict(variant=variant, output_latent=tmp / f"{name}_l.h5", window=window, model=N.dummy_model(variant))
    if variant == "post":
        cfg["output_functional"] = tmp / f"{name}_f.h5"
    return cfg, N.extract_locus_representation(table() if tbl is None else tbl, fasta, cfg)


def test_coordinate_centering_and_packing():
    assert N.center_len() == 24_576 and N.margin() == 20_480
    chrom = np.array(["chr1"] * 4 + ["chr2"])
    pos = np.array([1, 100, 24_577, 24_578, 5])
    plan = N.plan_windows(chrom, pos)
    assert plan == [(0, 2, 0), (2, 4, 24_576), (4, 5, 4)]  # chr boundary and centre-region cut
    for a, e, c0 in plan:
        off = pos[a:e] - 1 - N.window_start(c0)
        assert off.min() >= N.margin() and off.max() < N.WINDOW - N.margin()
    assert N.window_start(0) == -20_480


def test_tokens_padding_and_missing(fasta):
    tok, npad = N.fetch_tokens(fasta, "chr2", -10, 6000)
    assert (tok[:10] == N.TOK_N).all() and npad > 0 and tok[10] != N.TOK_N and tok[-1] == N.TOK_N
    bad = table(); bad.loc[0, "pos"] = np.nan
    with pytest.raises(ValueError):
        N.prepare_table(bad)
    dup = table(); dup.loc[1, "cpg_idx"] = 7
    with pytest.raises(ValueError):
        N.prepare_table(dup)
    with open(Path(fasta.filename)) as f:  # token lut: A,T,C,G,N = 6,7,8,9,10 as vocab.json
        assert [int(N._LUT[ord(c)]) for c in "ATCGN"] == [6, 7, 8, 9, 10]


def test_end_to_end_dim_determinism_roundtrip_adapter(fasta, tmp_path):
    cfg, s1 = run(fasta, tmp_path, name="a")
    _, s2 = run(fasta, tmp_path, name="b")
    assert s1["n_motif_mismatch"] == 0 and s1["n_windows_with_padding"] >= 1
    with h5py.File(cfg["output_latent"]) as a, h5py.File(tmp_path / "b_l.h5") as b:
        assert a["embedding"].shape == (6, N.LATENT_DIM) and a["embedding"].dtype == np.float16
        assert np.array_equal(a["embedding"][:], b["embedding"][:])
        assert np.isfinite(a["embedding"][:].astype(np.float32)).all()
        for k in ("genome_build", "source", "context_length", "pooling_rule", "orientation", "dtype", "native_dim", "extraction_mode",
                  "n_missing", "checkpoint_revision", "compression"):
            assert k in a.attrs
        assert a.attrs["genome_build"] == "GRCh38" and a.attrs["native_dim"] == N.LATENT_DIM and a.attrs["n_missing"] == 0
        assert a["chromosome"].shape == (6,) and a["coordinate"].shape == (6,)
    with h5py.File(cfg["output_functional"]) as f:
        assert f["embedding"].shape == (6, N.N_TRACKS) and (f["embedding"][:] >= 0).all()
    assert len(json.loads(Path(str(cfg["output_latent"]) + ".json").read_text())["sha256"]) == 64
    got, dim, ik, ek = inspect_representation_h5(Path(cfg["output_latent"]))
    assert dim == N.LATENT_DIM and (ik, ek) == ("cpg_idx", "embedding") and sorted(got) == [1, 3, 4, 5, 7, 9]
    st = HDF5RepresentationStore(Path(cfg["output_functional"]), np.array([9, 3, 12345], np.int64))
    assert st.coverage_mask.tolist() == [True, True, False] and st.dim == N.N_TRACKS
    with pytest.raises(FileExistsError):
        run(fasta, tmp_path, name="a")


def test_pre_variant_latent_only(fasta, tmp_path):
    cfg, s = run(fasta, tmp_path, name="pre", variant="pre")
    assert "sha256_functional" not in s and not (tmp_path / "pre_f.h5").exists()
    with h5py.File(cfg["output_latent"]) as a:
        assert a.attrs["representation"] == "ntv3_pre_latent_native"


def test_motif_mismatch_aborts(fasta, tmp_path):
    bad = table(); bad["pos"] = bad["pos"] + 5
    with pytest.raises(RuntimeError, match="coordinate audit"):
        run(fasta, tmp_path, tbl=bad, name="bad")


def test_no_label_dependency_and_locus_independence(fasta, tmp_path):
    import inspect
    assert "methyl" not in inspect.getsource(N).lower().replace("methylation objective", "")
    cfg, _ = run(fasta, tmp_path, name="full")
    cfg2, _ = run(fasta, tmp_path, tbl=table().iloc[[2]], name="sub")
    with h5py.File(cfg["output_latent"]) as a, h5py.File(cfg2["output_latent"]) as b:
        i = list(a["cpg_idx"][:]).index(9)
        assert np.array_equal(a["embedding"][i], b["embedding"][0])


def test_ten_loci_end_to_end(fasta, tmp_path):
    t = pd.DataFrame({"cpg_idx": np.arange(10), "chr": ["chr1"] * 5 + ["chr2"] * 5,
                      "pos": [30_001, 30_501, 100_002, 250_001, 30_001 + 0, 4_901, 21, 4_901, 21, 4_901]})
    t = t.iloc[[0, 1, 2, 3, 5, 6]].copy(); t["cpg_idx"] = np.arange(len(t))
    cfg, s = run(fasta, tmp_path, tbl=t, name="ten")
    assert s["n_loci"] == len(t) and s["n_motif_mismatch"] == 0


def test_v2_dummy_dim_lut_and_softmask(fasta, tmp_path):
    cfg = dict(variant="v2_post", output_latent=tmp_path / "v2.h5", window=W, model=N.dummy_model("v2_post", N.V2_LATENT_DIM))
    s = N.extract_locus_representation(table(), fasta, cfg)
    assert s["n_motif_mismatch"] == 0 and "sha256_functional" not in s
    with h5py.File(cfg["output_latent"]) as a:
        assert a["embedding"].shape == (6, 1024) and a.attrs["representation"] == "ntv3_v2_post" and a.attrs["native_dim"] == 1024
    lut = N.build_lut(dict(A=1, C=2, G=3, T=4, N=5), dict(A=11, C=12, G=13, T=14, N=15))
    assert [int(lut[ord(c)]) for c in "AcgTnX"] == [1, 12, 13, 4, 15, 5]
    assert int(N.build_lut(dict(A=1, C=2, G=3, T=4, N=5))[ord("c")]) == 2  # uppercase-only vocab folds lowercase


def test_v2_1mb_window_rule():
    assert N.center_len(N.V2_WINDOW) == 393_216 and N.margin(N.V2_WINDOW) == 327_680 and N.V2_WINDOW % 128 == 0


def test_v2_resume_matches_uninterrupted_and_guards(fasta, tmp_path):
    def counting(fail_at=None):
        fn, info = N.dummy_model("v2_post", N.V2_LATENT_DIM)
        calls = []

        def f(tok, rows):
            if fail_at is not None and len(calls) == fail_at:
                raise KeyboardInterrupt("simulated kill")
            calls.append(1)
            return fn(tok, rows)
        f.latent_dim = fn.latent_dim
        return (f, info), calls

    def cfg(name, model, shard=2):
        return dict(variant="v2_post", output_latent=tmp_path / f"{name}.h5", window=W, model=model, shard_windows=shard)

    m, calls = counting()
    ref = N.extract_locus_representation(table(), fasta, cfg("ref", m))
    assert len(calls) == 5 and not (tmp_path / "ref.h5.parts").exists()  # 5 windows, shards removed after assembly
    m, _ = counting(fail_at=3)
    with pytest.raises(KeyboardInterrupt):
        N.extract_locus_representation(table(), fasta, cfg("res", m))
    assert not (tmp_path / "res.h5").exists() and len(list((tmp_path / "res.h5.parts").glob("part_*.npz"))) == 1
    m, calls = counting()
    res = N.extract_locus_representation(table(), fasta, cfg("res", m))
    assert len(calls) == 3 and res["n_windows"] == 5 and "sha256_latent" in res  # shard 0 (2 windows) skipped
    with h5py.File(tmp_path / "ref.h5") as a, h5py.File(tmp_path / "res.h5") as b:
        assert np.array_equal(a["embedding"][:], b["embedding"][:]) and (a["embedding"][:] != 0).any(1).all()
    m, _ = counting(fail_at=1)  # a stale shard dir from another run (different shard size) must not be mixed in
    with pytest.raises(KeyboardInterrupt):
        N.extract_locus_representation(table(), fasta, cfg("mix", m))
    with pytest.raises(RuntimeError, match="different run"):
        N.extract_locus_representation(table(), fasta, cfg("mix", counting()[0], shard=3))


def test_v2_save_tracks_shards_resume_and_default_unchanged(fasta, tmp_path):
    def cfg(name, tracks, model):
        c = dict(variant="v2_post", output_latent=tmp_path / f"{name}.h5", window=W, model=model, shard_windows=2, save_tracks=tracks)
        return {**c, "output_functional": tmp_path / f"{name}_trk.h5"} if tracks else c
    mk = lambda: N.dummy_model("v2_post", N.V2_LATENT_DIM)
    base = N.extract_locus_representation(table(), fasta, cfg("base", False, mk()))
    assert "sha256_functional" not in base and not (tmp_path / "base_trk.h5").exists()  # default path: latent only, unchanged
    fn, info = mk()

    def killer(tok, rows):  # dies on the 4th window: shard 0 done, shard 1 half
        killer.n += 1
        if killer.n == 4:
            raise KeyboardInterrupt
        return fn(tok, rows)
    killer.n, killer.latent_dim, killer.track_table = 0, fn.latent_dim, fn.track_table
    with pytest.raises(KeyboardInterrupt):
        N.extract_locus_representation(table(), fasta, cfg("t", True, (killer, info)))
    with pytest.raises(RuntimeError, match="different run"):  # shards of a tracks run are not reusable without tracks
        N.extract_locus_representation(table(), fasta, cfg("t", False, mk()))
    N.extract_locus_representation(table(), fasta, cfg("t", True, mk()))  # resume with the same arguments
    with h5py.File(tmp_path / "t.h5") as a, h5py.File(tmp_path / "t_trk.h5") as f, h5py.File(tmp_path / "base.h5") as b:
        assert np.array_equal(a["embedding"][:], b["embedding"][:])  # embeddings identical with or without tracks
        E, F = a["embedding"][:], f["embedding"][:]
        assert F.shape == (6, N.N_TRACKS) and F.dtype == np.float16 and np.isfinite(F.astype(np.float32)).all() and (F != 0).any(1).all()
        assert len(f["track_id"]) == N.N_TRACKS and f.attrs["native_dim"] == N.N_TRACKS
        assert np.array_equal(f["cpg_idx"][:], a["cpg_idx"][:])
    assert len(pd.read_csv(str(tmp_path / "t_trk.h5") + ".tracks.csv")) == N.N_TRACKS
