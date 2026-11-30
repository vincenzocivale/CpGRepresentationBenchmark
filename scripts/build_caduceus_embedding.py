#!/usr/bin/env python3
"""Build the raw Caduceus-Ph locus store (R34: second frozen gLM, non-transformer) from the hg38 reference; no SVD/PCA.

Model: kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16 (Apache-2.0; BiMamba, 16 layers, d_model 256, pre-trained on hg38 with RC
augmentation, NOT RC-equivariant; needs mamba-ssm + causal-conv1d CUDA kernels). Same locus universe as the other stores (array_cpg_map.parquet,
408,399 CpGs), same HDF5 layout and `.h5.json` sidecar as build_ntv3_post_embedding.py, float16.

Locus embedding (frozen, reference sequence only, patient-agnostic): window 131,072 bp (the model's training length), no special tokens, char tokens
A7 C8 G9 T10 N11. Window rule = ntv3_post greedy packing with centre fraction 0.375: only the centre 49,152 bp are read, so every read base has >= 40,960 bp
of context on each side (Caduceus-Ph is bidirectional; ends of the window are not read). Read-out = last hidden state (after the final RMSNorm, 256-d) at the
cytosine base (1 bp, no pooling), MEAN of the forward pass and of the reverse-complement pass (RC window, position L-1-p), as the model card prescribes.
Out-of-chromosome input is N.

  GPU extraction (one process; resumable with --resume if the .tmp.h5 exists):
    python scripts/build_caduceus_embedding.py --out data/cache/representations/caduceus_ph_locus.h5
  Run from the repo root (writes configs/posthoc/caduceus_arms.yaml: arm id caduceus_ph_locus, family gLM).
  smoke: --limit 10 --out <other path> [--dummy: no model, no GPU, wiring test only]
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from pyfaidx import Fasta

from cpg_repr_benchmark.representations import ntv3_post as N

MODEL_ID = "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"
REVISION = "b0477522ac5d044ad03578aa724ec8e4bdbd405b"
WINDOW, DIM, FP16_MAX = 131_072, 256, 65000.0
FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
# ntv3_post.fetch_tokens ids (A6 T7 C8 G9 N10) -> Caduceus ids (A7 C8 G9 T10 N11); COMP = complement on Caduceus ids
TO_CAD = np.array([0] * 6 + [7, 10, 8, 9, 11], np.uint8)
COMP = np.arange(12, dtype=np.uint8); COMP[[7, 10, 8, 9]] = [10, 7, 9, 8]
assert (COMP[COMP] == np.arange(12)).all()


def load_model(device: str, dtype: str):
    """fn(tokens uint8 [L] Caduceus ids, rows int [n]) -> float32 [n, 256] = mean(forward, RC) last hidden state at `rows`."""
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True).eval().to(device)
    m = m.half() if dtype == "float16" else m.float()
    for p in m.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def fn(tok, rows):
        x = torch.from_numpy(np.stack([tok, COMP[tok[::-1]]]).astype(np.int64)).to(device)
        h = m(x).last_hidden_state.float()  # (2, L, 256)
        r = torch.as_tensor(rows, device=device)
        return ((h[0, r] + h[1, tok.shape[0] - 1 - r]) / 2).cpu().numpy()

    return fn, {"checkpoint": MODEL_ID, "checkpoint_revision": REVISION, "inference_dtype": dtype,
                "torch_version": str(torch.__version__), "transformers_version": N._pkg_version("transformers"),
                "mamba_ssm_version": N._pkg_version("mamba_ssm"), "causal_conv1d_version": N._pkg_version("causal_conv1d")}


def dummy_model():
    """Weight-free stand-in (wiring test only): fixed random projection of the one-hot +-2 neighbourhood of the read base on the forward strand."""
    W = np.random.default_rng(0).standard_normal((5 * 12, DIM)).astype(np.float32) / 8

    def fn(tok, rows):
        tk = np.pad(tok.astype(np.int64), 2, constant_values=11)
        oh = np.stack([tk[rows + k] for k in range(5)], 1)  # (n, 5) ids of positions r-2..r+2
        return (oh[..., None] == np.arange(12)).reshape(len(rows), -1).astype(np.float32) @ W

    return fn, {"checkpoint": "dummy", "checkpoint_revision": "none", "inference_dtype": "float32"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--registry", default="data/cpg/registries/array_cpg_map.parquet")
    p.add_argument("--fasta", default=FASTA)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float16")  # fp16 vs fp32 on TITAN RTX: cos 1.0000, max abs diff 0.005 (abs max 2.6), 2.7x faster
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tag", default="", help="non-default registry run (e.g. R45/R56): do not rewrite configs/posthoc/caduceus_arms.yaml")
    a = p.parse_args()
    out = Path(a.out); tmp = out.with_suffix(".tmp.h5")
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    reg = pd.read_parquet(a.registry, columns=["cpg_idx", "chr", "pos"])
    if a.limit:
        reg = reg.sample(a.limit, random_state=0)
    t = N.prepare_table(reg); n = len(t)
    chrom, pos = t["chr"].to_numpy(), t["pos"].to_numpy(np.int64)
    plan = N.plan_windows(chrom, pos, WINDOW); n_win = len(plan); mg = N.margin(WINDOW)
    fa = Fasta(a.fasta, as_raw=True, sequence_always_upper=True)
    fn, info = dummy_model() if a.dummy else load_model(a.device, a.dtype)
    if a.resume and tmp.exists():
        h = h5py.File(tmp, "r+"); w0 = int(h.attrs["windows_done"])
        assert (h["cpg_idx"][:] == t.cpg_idx.to_numpy()).all(), "resume: locus order differs"
    else:
        h, w0 = h5py.File(tmp, "w"), 0
        h.create_dataset("cpg_idx", data=t.cpg_idx.to_numpy(np.int64))
        h.create_dataset("chromosome", data=chrom.astype("S8"))
        h.create_dataset("coordinate", data=pos)
        h.create_dataset("embedding", shape=(n, DIM), dtype="float16", chunks=(min(1024, n), DIM))
        h.attrs.update(windows_done=0, n_motif_mismatch=0, n_windows_with_padding=0, n_loci_in_padded_windows=0)
    E, bad, padw, padl = h["embedding"], int(h.attrs["n_motif_mismatch"]), int(h.attrs["n_windows_with_padding"]), int(h.attrs["n_loci_in_padded_windows"])
    t0 = time.time()
    for k in range(w0, n_win):
        s, e, c0 = plan[k]
        start = N.window_start(c0, WINDOW)
        tk, npad = N.fetch_tokens(fa, chrom[s], start, WINDOW)
        off = pos[s:e] - 1 - start  # index of the cytosine in the window
        assert off.min() >= mg and off.max() < WINDOW - mg, "window rule violated"
        c = N._C
        ok = ((tk[off] == c) & (tk[np.minimum(off + 1, WINDOW - 1)] == N._G)) | ((tk[off] == N._G) & (tk[off - 1] == c))  # CpG motif audit
        bad += int((~ok).sum()); padw += bool(npad); padl += (e - s) * bool(npad)
        tok = TO_CAD[tk]
        assert (COMP[tok[::-1]][WINDOW - 1 - off] == COMP[tok[off]]).all()  # RC index mapping
        z = fn(tok, off)
        if not np.isfinite(z).all() or np.abs(z).max() > FP16_MAX:
            raise FloatingPointError(f"non-finite or fp16-overflow output in window {k}")
        E[s:e] = z.astype(np.float16)
        if (k + 1) % 200 == 0 or k + 1 == n_win:
            h.attrs.update(windows_done=k + 1, n_motif_mismatch=bad, n_windows_with_padding=padw, n_loci_in_padded_windows=padl); h.flush()
            print(f"step {k + 1}/{n_win} windows, {e}/{n} loci, {(time.time() - t0) / (k + 1 - w0):.3f} s/window, motif_bad={bad}", flush=True)
    if bad / max(n, 1) > 0.05:
        raise RuntimeError(f"coordinate audit failed: {bad}/{n} CpG motif mismatches (genome build/offset problem)")
    meta = dict(
        n_loci=int(n), genome_build=N.GENOME_BUILD, source=MODEL_ID, context_length=WINDOW, resolution_bp=1, read_region_bp=N.center_len(WINDOW),
        min_context_each_side_bp=mg, coordinate_convention="1-based position of CpG cytosine; read at that single base (0-based index pos-1)",
        pooling_rule="no pooling: last hidden state (after final RMSNorm, 256-d) at the single base of the cytosine",
        orientation="mean of forward pass and reverse-complement pass (RC window, position L-1-p); Caduceus-Ph is not RC-equivariant",
        window_rule=f"ntv3_post greedy packing, window {WINDOW}; centre region [c0, c0+{N.center_len(WINDOW)}) read, c0 = first uncovered CpG; >= {mg} bp context each side; no special tokens",
        padding="N token (11) outside chromosome", dtype="float16", n_missing=0, n_windows=int(n_win), n_windows_with_padding=padw,
        n_loci_in_padded_windows=padl, n_motif_mismatch=bad, patient_specific=False, compression="none (raw native tensor)",
        locus_fit_scope="external_pretrained", supervision="self_supervised_sequence_only", representation="caduceus_ph_locus", native_dim=DIM,
        extraction_mode="last_hidden_state of kuleshov-group Caduceus-Ph 131k (bidirectional Mamba), mean of both strands",
        peak_cpu_maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, created_utc=datetime.now(timezone.utc).isoformat(), **info)
    h.attrs.update({k: (v if v is not None else "") for k, v in meta.items()})
    h.close(); tmp.replace(out)
    meta["sha256"] = N.sha256_file(out)
    out.with_suffix(out.suffix + ".json").write_text(json.dumps(meta, indent=2, default=str))
    if not (a.limit or a.dummy or a.tag):  # register the arm so load_arm_specs (R25/R31/R19/R33/R26) finds it
        arm = dict(id="caduceus_ph_locus", role="posthoc_comparator", posthoc_comparator=True, family="gLM", store_h5=str(out), sha256=meta["sha256"], dim=DIM,
                   dtype="float16", provenance=dict(source=meta["extraction_mode"], supervision=meta["supervision"], locus_fit_scope="external_pretrained",
                                                    patient_specific=False, genome_build=N.GENOME_BUILD))
        Path("configs/posthoc/caduceus_arms.yaml").write_text("# POST-HOC raw Caduceus-Ph latent arm (auto-written by scripts/build_caduceus_embedding.py)\n" + yaml.safe_dump({"arms": [arm]}, sort_keys=False))
    print(json.dumps({k: meta[k] for k in ("n_loci", "n_windows", "n_motif_mismatch", "sha256")}))


if __name__ == "__main__":
    main()
