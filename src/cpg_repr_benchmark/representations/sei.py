"""Sei (FunctionLab/sei-framework) locus representations: reference sequence in, no patient data, no labels.

Definitions (see docs/SEI_REPRESENTATION.md):
  * window: 4096 bp of GRCh38 reference centred on the CpG cytosine. Registry `pos` is 1-based, so
    pos0 = pos - 1 and window = fasta[pos0 - 2048 : pos0 + 2048] -> the cytosine is index 2048 (2048 bp to its
    left, 2047 to its right; the 4096-bp window has no exact centre base). Out-of-chromosome bases are 'N'.
  * encoding (identical to selene_sdk Genome): A,C,G,T one-hot in that channel order, any other base = 0.25 x4.
  * sei_latent_native: the tensor entering the classifier = output of `spline_tr` (960 channels x 16 spline
    bins) flattened channel-major to 15,360 dims, FORWARD strand only (no canonical Sei latent is published).
  * sei_functional_native: the 21,907 sigmoid chromatin-profile probabilities, averaged over forward and
    reverse-complement input exactly as the official config (`non_strand_specific: mean`, selene
    NonStrandSpecific). Stored as float16 probabilities, no further transform.
Stores follow the repo contract: /cpg_idx int64 + /embedding float16 (+ extra /chrom, /pos, /pad_left, /pad_right).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd

WINDOW = 4096
HALF = WINDOW // 2  # cytosine sits at window index HALF
N_FEATURES = 21907
LATENT_DIM = 960 * 16
GENOME_BUILD = "GRCh38"
_LUT = np.full(256, -1, np.int8)
for _i, _b in enumerate(b"ACGT"):
    _LUT[_b] = _LUT[_b + 32] = _i


# ------------------------------------------------------------------------------------------------ windows
def window_bounds(pos1: int) -> tuple[int, int]:
    """0-based half-open [start, end) of the 4096-bp window for a 1-based cytosine position."""
    s = int(pos1) - 1 - HALF
    return s, s + WINDOW


def fetch_window(fasta, chrom: str, pos1: int) -> tuple[str, int, int]:
    """(upper-case 4096-mer, n_pad_left, n_pad_right); out-of-chromosome bases are 'N'."""
    s, e = window_bounds(pos1)
    length = len(fasta[chrom])
    lo, hi = max(s, 0), min(e, length)
    core = str(fasta[chrom][lo:hi]).upper() if hi > lo else ""
    pl, pr = lo - s, e - hi
    if hi <= lo:
        pl, pr = WINDOW, 0
    seq = "N" * pl + core + "N" * pr
    assert len(seq) == WINDOW
    return seq, pl, pr


def one_hot(seqs: list[str]) -> np.ndarray:
    """[B, 4, L] float32, ACGT channels; non-ACGT = 0.25 on every channel (selene convention)."""
    arr = np.frombuffer("".join(seqs).encode("ascii"), np.uint8).reshape(len(seqs), -1)
    idx = _LUT[arr]
    out = np.full((len(seqs), 4, arr.shape[1]), 0.25, np.float32)
    for c in range(4):
        m = idx == c
        out[:, c][m] = 1.0
        for o in range(4):
            if o != c:
                out[:, o][m] = 0.0
    return out


def revcomp(x):
    """Reverse complement of a one-hot batch [B,4,L] (works for torch or numpy): flip channels (ACGT->TGCA) and length."""
    return x.flip(1).flip(2) if hasattr(x, "flip") else x[:, ::-1, ::-1]


# ------------------------------------------------------------------------------------------------ model
def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sei_model(model_dir: str | Path, device: str = "cuda"):
    """Official architecture (model/sei.py) + official weights (model/sei.pth) from the extracted sei_model.tar.gz."""
    import torch

    model_dir = Path(model_dir)
    spec = importlib.util.spec_from_file_location("sei_official", model_dir / "sei.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.Sei(sequence_length=WINDOW, n_genomic_features=N_FEATURES)
    state = torch.load(model_dir / "sei.pth", map_location="cpu", weights_only=True)
    state = {k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


class SeiRunner:
    """__call__(onehot [B,4,L] float32 np) -> (latent_fwd [B,15360], profile_mean [B,21907], profile_fwd [B,21907]) numpy float32.

    Works with any module that exposes `.spline_tr` and returns sigmoid profiles (so tests can use a tiny stand-in).
    """

    def __init__(self, model, device: str = "cuda", amp: bool = False):
        import torch

        self.model, self.device, self.amp, self._torch = model, device, amp, torch
        self._cap: dict = {}
        model.spline_tr.register_forward_hook(lambda m, i, o: self._cap.__setitem__("z", o))

    def __call__(self, x: np.ndarray):
        torch = self._torch
        with torch.no_grad(), torch.autocast("cuda", enabled=self.amp):
            xt = torch.from_numpy(x).to(self.device)
            p_f = self.model(xt).float()
            z = self._cap["z"].float().reshape(len(x), -1)
            p_r = self.model(revcomp(xt)).float()
            return z.cpu().numpy(), ((p_f + p_r) / 2).cpu().numpy(), p_f.cpu().numpy()


# ------------------------------------------------------------------------------------------------ extraction
@dataclass
class ExtractConfig:
    outputs: dict  # mode name -> {"path": ..., "dim": int}  (modes: latent_native, functional_native, functional_forward)
    batch_size: int = 64
    checkpoint: str = "sei.pth"
    checkpoint_sha256: str = ""
    model_source: str = "https://github.com/FunctionLab/sei-framework (Zenodo 10.5281/zenodo.4906997, sei_model.tar.gz)"
    on_missing: str = "error"  # 'error' | 'skip' (skipped loci are counted, never silently dropped)
    max_ref_mismatch: int = 0  # loci whose base at the cytosine is not C (nor G) or next base not G -> abort above this
    runner: Callable | None = None
    log: Callable = print
    first_batch_stats: dict = field(default_factory=dict)


MODE_SELECT = {"latent_native": 0, "functional_native": 1, "functional_forward": 2}


def check_cpg_context(seq: str) -> bool:
    """True when the cytosine at HALF is part of a CpG on either strand: 'CG' at [HALF, HALF+2) (C at HALF)."""
    return seq[HALF : HALF + 2] == "CG"


def _sha_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def extract_locus_representation(cpg_table: pd.DataFrame, fasta, config: ExtractConfig) -> dict:
    """Stream the 4096-bp windows of `cpg_table` (cols cpg_idx, chr, pos[1-based]) through Sei in batches and write
    each requested store incrementally (chunked HDF5, <= batch x D in RAM). Returns the report (also in the sidecars)."""
    tab = cpg_table.sort_values(["chr", "pos"]).reset_index(drop=True)
    if tab["cpg_idx"].duplicated().any():
        raise ValueError("duplicate cpg_idx in cpg_table")
    chroms = set(fasta.keys())
    lens = {c: len(fasta[c]) for c in tab["chr"].unique() if c in chroms}
    bad = ~tab["chr"].isin(chroms) | (tab["pos"] < 1) | (tab["pos"] > tab["chr"].map(lens).fillna(0))
    n_missing = int(bad.sum())
    missing_ids = tab.loc[bad, "cpg_idx"].to_numpy(np.int64)
    if n_missing and config.on_missing == "error":
        raise ValueError(f"{n_missing} loci have a chromosome absent from the FASTA or position out of range: {missing_ids[:5]}")
    tab = tab.loc[~bad].reset_index(drop=True)
    n = len(tab)
    runner = config.runner
    ids = tab["cpg_idx"].to_numpy(np.int64)
    chrom = tab["chr"].astype(str).to_numpy()
    pos = tab["pos"].to_numpy(np.int64)
    sel = {m: MODE_SELECT[m] for m in config.outputs}
    tmp = {m: Path(str(o["path"]) + ".tmp") for m, o in config.outputs.items()}
    handles, dsets = {}, {}
    for m, o in config.outputs.items():
        Path(o["path"]).parent.mkdir(parents=True, exist_ok=True)
        h = h5py.File(tmp[m], "w")
        h.create_dataset("cpg_idx", data=ids, dtype="int64")
        h.create_dataset("chrom", data=chrom.astype("S5"))
        h.create_dataset("pos", data=pos, dtype="int64")
        dsets[m] = h.create_dataset("embedding", shape=(n, o["dim"]), dtype="float16", chunks=(min(256, n), o["dim"]))
        handles[m] = h
    pad_l, pad_r = np.zeros(n, np.int16), np.zeros(n, np.int16)
    n_noncg = n_nonfinite = 0
    bs = config.batch_size
    for b0 in range(0, n, bs):
        b1 = min(b0 + bs, n)
        seqs = []
        for i in range(b0, b1):
            s, pl, pr = fetch_window(fasta, chrom[i], int(pos[i]))
            pad_l[i], pad_r[i] = pl, pr
            if not check_cpg_context(s):
                n_noncg += 1
                if n_noncg > config.max_ref_mismatch:
                    raise AssertionError(f"coordinate mismatch: {chrom[i]}:{pos[i]} (cpg_idx {ids[i]}) is not a CpG cytosine ({s[HALF-2:HALF+3]})")
            seqs.append(s)
        outs = runner(one_hot(seqs))
        for m in config.outputs:
            arr = outs[sel[m]]
            if not np.isfinite(arr).all():
                n_nonfinite += int((~np.isfinite(arr)).sum())
                raise FloatingPointError(f"non-finite values in batch starting at row {b0} ({m})")
            if arr.shape[1] != config.outputs[m]["dim"]:
                raise ValueError(f"{m}: got dim {arr.shape[1]}, expected {config.outputs[m]['dim']}")
            dsets[m][b0:b1] = arr.astype(np.float16)
        if b0 == 0:
            config.log("first batch ok", {m: outs[sel[m]].shape for m in config.outputs})
        if (b0 // bs) % 200 == 0:
            config.log(f"{b1}/{n}")
    report = {
        "n_loci_input": int(len(cpg_table)), "n_loci_embedded": int(n), "n_missing": n_missing, "missing_cpg_idx_head": missing_ids[:20].tolist(),
        "n_edge_padded": int(((pad_l > 0) | (pad_r > 0)).sum()), "n_pad_left_loci": int((pad_l > 0).sum()),
        "n_pad_right_loci": int((pad_r > 0).sum()), "max_padding_bp": int(max(pad_l.max(initial=0), pad_r.max(initial=0))),
        "n_ref_mismatch": int(n_noncg), "n_nonfinite": int(n_nonfinite),
        "cpg_idx_sha256": _sha_array(ids),
    }
    for m, h in handles.items():
        h.create_dataset("pad_left", data=pad_l)
        h.create_dataset("pad_right", data=pad_r)
        o = config.outputs[m]
        meta = store_metadata(m, o["dim"], config, report)
        h.attrs.update({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in meta.items()})
        h.close()
        Path(tmp[m]).replace(o["path"])
        meta["sha256"] = file_sha256(o["path"])
        Path(str(o["path"]) + ".json").write_text(json.dumps({**meta, "report": report}, indent=2, default=str))
    return report


MODE_DOC = {
    "latent_native": ("pre-head tensor: output of spline_tr (960 ch x 16 bins) flattened channel-major, forward strand only", "forward"),
    "functional_native": ("sigmoid chromatin profile, 21,907 tracks, probabilities (no transform)", "mean of forward and reverse-complement (official non_strand_specific: mean)"),
    "functional_forward": ("sigmoid chromatin profile, 21,907 tracks, probabilities (sensitivity: forward only)", "forward"),
}


def store_metadata(mode: str, dim: int, config: ExtractConfig, report: dict) -> dict:
    desc, orient = MODE_DOC[mode]
    return {
        "representation": f"sei_{mode}", "extraction_mode": mode, "definition": desc, "native_dim": int(dim), "embedding_dim": int(dim),
        "genome_build": GENOME_BUILD, "coordinate_convention": "registry pos = 1-based position of the CpG cytosine (C of CG); window start0 = pos-1-2048",
        "cytosine_window_index": HALF, "context_length": WINDOW, "pooling_rule": "none (no per-position latent; whole 4096-bp window -> one vector)",
        "orientation": orient, "dtype": "float16", "checkpoint": config.checkpoint, "checkpoint_sha256": config.checkpoint_sha256,
        "version": "sei-framework Zenodo 4906997 (model) / sei.pth", "source": config.model_source, "n_missing": report["n_missing"],
        "n_loci": report["n_loci_embedded"], "n_edge_padded": report["n_edge_padded"], "cpg_idx_sha256": report["cpg_idx_sha256"],
        "patient_specific": False, "supervision": "supervised on 21,907 ENCODE/Roadmap chromatin profiles (not methylation); reference-sequence-only input at inference",
        "locus_fit_scope": "external_pretrained", "created_utc": datetime.now(timezone.utc).isoformat(),
    }
