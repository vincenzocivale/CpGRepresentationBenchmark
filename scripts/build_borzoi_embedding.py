#!/usr/bin/env python3
"""Build / audit the Borzoi locus stores (native_frozen, reference-sequence only, hg38).

  extract : stream latent (1920-d, replicate 0) + functional (7,611 tracks, 4-replicate mean) stores in one pass
  svd     : borzoi_functional_svd256 = uncentered randomized TruncatedSVD-256 (regulatory SVD-256 policy), fit on chr1-19 only
  audit   : random coordinate audit (reference C/G check, bin geometry, re-extraction with a differently-centred window)

Always run GPU steps as: flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_borzoi_embedding.py extract ...
Prespecification: outputs/representation_audit/borzoi_prespecification.md
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpg_repr_benchmark.representations import borzoi as B  # noqa: E402

REGISTRY = "data/cpg/registries/array_cpg_map.parquet"
FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
OUT = Path("data/cache/representations")
LATENT, FUNC, SVD = "borzoi_latent_native", "borzoi_functional_native", "borzoi_functional_svd256"
AUDIT = Path("outputs/representation_audit")


def cmd_extract(a):
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    suffix = a.suffix
    cfg = B.BorzoiExtractConfig(latent_path=a.out_dir / f"{LATENT}{suffix}.h5", functional_path=a.out_dir / f"{FUNC}{suffix}.h5",
                                device=a.device, precision=a.precision, limit=a.limit, batch_tiles=a.batch_tiles,
                                extra_attrs={"registry": a.registry, "fasta": a.fasta, "prespecification": str(AUDIT / "borzoi_prespecification.md")})
    if a.skip_functional:
        cfg.functional_path = None
    runner = None
    if a.first_batch_log:
        # log peak host RAM + GPU VRAM after the first batch via a wrapping runner
        import torch
        runner = B.BorzoiRunner(cfg.replicates, cfg.latent_replicate, cfg.device, cfg.precision)
        inner, seen = runner.__call__, {"n": 0}

        class W:
            latent_dim, n_tracks, metadata = runner.latent_dim, runner.n_tracks, runner.metadata
            def __call__(self, x, bins):
                out = inner(x, bins)
                if seen["n"] == 0:
                    msg = {"peak_cpu_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                           "peak_gpu_vram_GB": torch.cuda.max_memory_allocated() / 1e9}
                    print("FIRST_BATCH_RESOURCES", json.dumps(msg), flush=True)
                    (AUDIT / "borzoi_first_batch_resources.json").write_text(json.dumps(msg))
                seen["n"] += 1
                return out
        runner = W()
    res = B.extract_locus_representation(reg, a.fasta, cfg, runner=runner)
    print(json.dumps(res, indent=2))
    (AUDIT / f"borzoi_extraction_summary{suffix}.json").write_text(json.dumps(res, indent=2))


def cmd_svd(a):
    from sklearn.decomposition import TruncatedSVD
    from cpg_repr_benchmark.encode_atlas.compression import _flip_signs, array_sha256, split_loci
    src = a.out_dir / f"{FUNC}.h5"
    with h5py.File(src, "r") as h:
        ids = h["cpg_idx"][:]
        X = h["embedding"][:].astype(np.float32)
    fit, held = split_loci("discovery_chr1_19", ids, a.registry)
    fit_mask = np.isin(ids, fit.cpg_idx if hasattr(fit, "cpg_idx") else fit.loci)
    Xf = X[fit_mask]
    print("fit rows", Xf.shape, "heldout rows", len(held), flush=True)
    svd = TruncatedSVD(n_components=256, algorithm="randomized", n_iter=7, n_oversamples=20, random_state=17).fit(Xf)
    comps = _flip_signs(svd.components_.astype(np.float32))
    Z = X @ comps.T
    Zf = Z[fit_mask]
    tot_energy = float((Xf.astype(np.float64) ** 2).sum())
    comp_energy = (Zf.astype(np.float64) ** 2).sum(0)
    cum = np.cumsum(comp_energy) / tot_energy
    var_tot = float(Xf.astype(np.float64).var(0).sum())
    cvar = np.cumsum(Zf.astype(np.float64).var(0)) / var_tot
    sd = Xf.std(0)
    stats = {"n_fit_loci": int(fit_mask.sum()), "fit_loci_sha256": fit.sha256, "n_heldout_rows_out_of_fit": int(len(held)),
             "functional_dims": int(X.shape[1]),
             "functional_nonconstant_dims_fit": int((sd > 1e-8).sum()), "functional_dims_sd_gt_1e-4": int((sd > 1e-4).sum()),
             "svd_dims": 256, "svd_nonconstant_dims": int((Z.std(0) > 1e-8).sum()),
             "cumulative_uncentered_energy": {str(k): float(cum[k - 1]) for k in (1, 16, 32, 64, 128, 256)},
             "cumulative_centered_variance": {str(k): float(cvar[k - 1]) for k in (1, 16, 32, 64, 128, 256)},
             "policy": "uncentered randomized TruncatedSVD(256, n_iter=7, n_oversamples=20, seed=17), no column scaling, sign flip; fit chr1-19 only",
             "input_scale": "native squashed-scale softplus head output, 4-replicate mean"}
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "borzoi_svd256_audit.json").write_text(json.dumps(stats, indent=2))
    target = a.out_dir / f"{SVD}.h5"
    with h5py.File(target, "w") as h:
        h.create_dataset("cpg_idx", data=ids, dtype="int64")
        h.create_dataset("embedding", data=Z.astype(np.float32))
        h.attrs.update(representation=SVD, genome_build=B.GENOME_BUILD, patient_specific=False, supervision="supervised_multimodal_functional_genomics",
                       source_store=str(src), fit_protocol="discovery_chr1_19", n_fit_loci=int(fit_mask.sum()), fit_loci_sha256=fit.sha256,
                       created_utc=datetime.now(timezone.utc).isoformat(), native_dim=256, dtype="float32",
                       note="rows of chr20-22 are out-of-fit (transformed only)")
    np.savez(a.out_dir / f"{SVD}.compressor.npz", components=comps, seed=17)
    stats["sha256"] = B.file_sha256(target)
    Path(str(target) + ".json").write_text(json.dumps(stats, indent=2))
    (AUDIT / "borzoi_svd256_audit.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def cmd_audit(a):
    from pyfaidx import Fasta
    rng = np.random.default_rng(a.seed)
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    s = reg.iloc[rng.choice(len(reg), a.n, replace=False)].reset_index(drop=True)
    pos0 = s.pos.to_numpy() - 1
    cg = [(str(fa[c][p:p + 2]) == "CG") for c, p in zip(s.chr, pos0)]
    c_only = [str(fa[c][p]) == "C" for c, p in zip(s.chr, pos0)]
    res = {"n": int(a.n), "seed": a.seed, "reference_CG_at_cytosine_fraction": float(np.mean(cg)),
           "reference_C_at_pos_fraction": float(np.mean(c_only)),
           "G_in_same_32bp_bin_fraction": float(np.mean((pos0 // 32) == ((pos0 + 1) // 32)))}
    # independent re-extraction: window whose output start is aligned so the CpG's bin is the CENTRAL region of a custom window
    runner = B.BorzoiRunner((0, 1, 2, 3), 0, a.device, "fp16")
    stores = {}
    for name, path in (("latent", a.out_dir / f"{LATENT}.h5"), ("functional", a.out_dir / f"{FUNC}.h5")):
        h = h5py.File(path, "r")
        stores[name] = (h, pd.Series(np.arange(h["cpg_idx"].shape[0]), index=h["cpg_idx"][:]))
    cos_l, cos_f, bin_ok = [], [], []
    for i, r in s.iterrows():
        p = int(pos0[i])
        gb = p // 32
        start = (gb - B.OUT_BINS // 2) * 32 - B.CROP_BP  # output window centred exactly on the CpG bin (shift != tiling)
        x = B.one_hot_window(fa, r.chr, start)[None]
        lb = np.array([B.OUT_BINS // 2])
        assert (start + B.CROP_BP + lb * 32 <= p).all() and (p < start + B.CROP_BP + (lb + 1) * 32).all()
        bin_ok.append(True)
        lat, fun = runner(x, [lb])
        rows = [stores[k][1].loc[r.cpg_idx] for k in ("latent", "functional")]
        assert int(stores["latent"][0]["cpg_idx"][rows[0]]) == r.cpg_idx
        sl = stores["latent"][0]["embedding"][rows[0]].astype(np.float64)
        sf = stores["functional"][0]["embedding"][rows[1]].astype(np.float64)
        cos_l.append(float(np.dot(sl, lat[0][0]) / (np.linalg.norm(sl) * np.linalg.norm(lat[0][0]) + 1e-12)))
        cos_f.append(float(np.corrcoef(sf, fun[0][0])[0, 1]))
    res.update(bin_geometry_ok_fraction=float(np.mean(bin_ok)),
               latent_cosine_store_vs_recentered=dict(mean=float(np.mean(cos_l)), min=float(np.min(cos_l)), p05=float(np.percentile(cos_l, 5))),
               functional_pearson_store_vs_recentered=dict(mean=float(np.mean(cos_f)), min=float(np.min(cos_f)), p05=float(np.percentile(cos_f, 5))),
               note="store rows use core-tiling windows; the check re-extracts with the CpG bin at the exact centre of a different window (context shift only)")
    res["pass"] = bool(res["reference_CG_at_cytosine_fraction"] > 0.99 and res["latent_cosine_store_vs_recentered"]["mean"] > 0.9)
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "borzoi_coord_audit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["extract", "svd", "audit"])
    p.add_argument("--registry", default=REGISTRY)
    p.add_argument("--fasta", default=FASTA)
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--suffix", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", default="fp16")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-tiles", type=int, default=4)
    p.add_argument("--skip-functional", action="store_true")
    p.add_argument("--first-batch-log", action="store_true")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261007)
    a = p.parse_args()
    {"extract": cmd_extract, "svd": cmd_svd, "audit": cmd_audit}[a.cmd](a)


if __name__ == "__main__":
    main()
