#!/usr/bin/env python3
"""Build the Sei locus stores (native_frozen, locus_only) from the GRCh38 reference.

  extract: window -> official Sei -> data/cache/representations/sei_{latent_native,functional_native}.h5
  svd256:  label-free SVD-256 of sei_functional_native (same policy as scripts/build_regulatory_embeddings.py:
           uncentered truncated SVD, fit on discovery_chr1_19 loci only, ALL loci transformed, chr20-22 out-of-fit,
           deterministic sign flip, float32). Computed exactly from the 21907x21907 Gram matrix on the GPU.

  flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_sei_embedding.py extract --model-dir data/external/sei/model
  flock /data2/home/vcivale/.gpu_extract.lock python scripts/build_sei_embedding.py svd256
  add --limit N (and --tag smoke) for a small run.
"""
from __future__ import annotations

import argparse
import json
import resource
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

from cpg_repr_benchmark.encode_atlas.compression import array_sha256, assert_disjoint, split_loci
from cpg_repr_benchmark.representations import sei

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
OUT = Path("data/cache/representations")
DIMS = {"latent_native": sei.LATENT_DIM, "functional_native": sei.N_FEATURES, "functional_forward": sei.N_FEATURES}


def names(tag: str):
    t = f"_{tag}" if tag else ""
    return {m: OUT / f"sei_{m}{t}.h5" for m in DIMS}, OUT / f"sei_functional_svd256{t}.h5"


def cmd_extract(a):
    import torch

    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    if a.limit:
        reg = reg.sample(a.limit, random_state=0)
    paths, _ = names(a.tag)
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    ck = Path(a.model_dir) / "sei.pth"
    model = sei.load_sei_model(a.model_dir, a.device)
    runner = sei.SeiRunner(model, a.device, amp=False)
    stats = {}

    def log(*m):
        print(*m, flush=True)
        if "first batch ok" in m:
            stats["cpu_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            if a.device == "cuda":
                stats["gpu_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print("first-batch resources", stats, flush=True)

    modes = a.modes
    cfg = sei.ExtractConfig(outputs={m: {"path": str(paths[m]), "dim": DIMS[m]} for m in modes}, batch_size=a.batch_size,
                            checkpoint=str(ck), checkpoint_sha256=sei.file_sha256(ck), runner=runner, log=log)
    rep = sei.extract_locus_representation(reg, fa, cfg)
    rep["resources_first_batch"] = stats
    rep["cpu_maxrss_gb_end"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(json.dumps(rep, indent=2))
    Path("outputs/representation_audit").mkdir(parents=True, exist_ok=True)
    Path(f"outputs/representation_audit/sei_extraction_report{'_' + a.tag if a.tag else ''}.json").write_text(json.dumps(rep, indent=2))
    del model, runner
    if a.device == "cuda":
        torch.cuda.empty_cache()


def cmd_svd256(a):
    import torch

    paths, target = names(a.tag)
    src = paths["functional_native"]
    dev = torch.device(a.device)
    with h5py.File(src, "r") as h:
        ids = h["cpg_idx"][:]
        X = h["embedding"]
        fit, heldout = split_loci("discovery_chr1_19", ids, a.registry)
        assert_disjoint(fit, heldout)
        fit_mask = np.isin(ids, fit.cpg_idx)
        D = X.shape[1]
        chunk = 8192
        G = torch.zeros(D, D, dtype=torch.float64, device=dev)
        s1 = torch.zeros(D, dtype=torch.float64, device=dev)
        s2 = torch.zeros(D, dtype=torch.float64, device=dev)
        n_fit = 0
        for s in range(0, len(ids), chunk):
            m = fit_mask[s:s + chunk]
            if not m.any():
                continue
            x = torch.from_numpy(X[s:s + chunk][m].astype(np.float32)).to(dev)
            G += (x.T @ x).double()
            s1 += x.double().sum(0)
            s2 += (x.double() ** 2).sum(0)
            n_fit += int(m.sum())
        total = float(torch.trace(G))
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp(min=0)
        V = evecs[:, order[:a.dim]].float()
        del G, evecs
        idx = V.abs().argmax(0)
        sgn = torch.where(V[idx, torch.arange(V.shape[1])] < 0, -1.0, 1.0)
        V = V * sgn[None]
        out = target.with_suffix(".tmp.h5")
        Z = np.empty((len(ids), a.dim), np.float32)
        for s in range(0, len(ids), chunk):
            x = torch.from_numpy(X[s:s + chunk].astype(np.float32)).to(dev)
            Z[s:s + chunk] = (x @ V).cpu().numpy()
        assert np.isfinite(Z).all()
        ev = evals.cpu().numpy()
        cum = np.cumsum(ev) / total
        zf = Z[fit_mask].astype(np.float64)
        var = zf.var(0)
        mean_t = s1.cpu().numpy() / n_fit
        var_t = s2.cpu().numpy() / n_fit - mean_t ** 2
        pr = float(var.sum() ** 2 / (var ** 2).sum())
        audit = {
            "source_store": str(src), "fit_protocol": "discovery_chr1_19", "n_fit_loci": int(n_fit), "fit_loci_sha256": fit.sha256,
            "n_heldout_rows_out_of_fit": int(heldout.size), "input_dim": int(D),
            "input_nonconstant_tracks_fit": int((var_t > 1e-10).sum()), "uncentered_total_energy": total,
            "cumulative_svd_energy": {str(k): float(cum[k - 1]) for k in (1, 8, 16, 32, 64, 128, 256) if k <= a.dim},
            "effective_nonconstant_dims_var_gt_1e-8": int((var > 1e-8).sum()),
            "participation_ratio_of_embedding_variance": pr, "dim": int(a.dim),
            "embedding_variance_first8": var[:8].tolist(), "embedding_variance_last": float(var[-1]),
            "all_finite": True, "sign_convention": "largest-|loading| entry of each component positive",
        }
        with h5py.File(out, "w") as o:
            o.create_dataset("cpg_idx", data=ids, dtype="int64")
            o.create_dataset("embedding", data=Z, dtype="float32")
            o.attrs.update(representation="sei_functional_svd256", patient_specific=False, supervision="none (compression of Sei profile)",
                           genome_build="GRCh38", fit_protocol="discovery_chr1_19", n_fit_loci=n_fit, fit_loci_sha256=fit.sha256,
                           source_store=str(src), native_dim=int(a.dim), extraction_mode="functional_svd256",
                           created_utc=datetime.now(timezone.utc).isoformat(), note="rows of chr20-22 are out-of-fit (transformed only)")
        out.replace(target)
    sha = sei.file_sha256(target)
    side = {**audit, "sha256": sha, "source_sha256": sei.file_sha256(src), "dtype": "float32", "genome_build": "GRCh38",
            "method": "uncentered truncated SVD via exact Gram eigendecomposition (float64)", "n_loci": int(len(ids))}
    Path(str(target) + ".json").write_text(json.dumps(side, indent=2))
    Path("outputs/representation_audit").mkdir(parents=True, exist_ok=True)
    Path(f"outputs/representation_audit/sei_svd256_audit{'_' + a.tag if a.tag else ''}.json").write_text(json.dumps(side, indent=2))
    print(json.dumps(side, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "svd256"):
        s = sub.add_parser(name)
        s.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
        s.add_argument("--tag", default="")
        s.add_argument("--device", default="cuda")
    e = sub.choices["extract"]
    e.add_argument("--fasta", default=FASTA)
    e.add_argument("--model-dir", default="data/external/sei/model")
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--modes", nargs="+", default=["latent_native", "functional_native"], choices=list(DIMS))
    sub.choices["svd256"].add_argument("--dim", type=int, default=256)
    a = p.parse_args()
    {"extract": cmd_extract, "svd256": cmd_svd256}[a.cmd](a)


if __name__ == "__main__":
    main()
