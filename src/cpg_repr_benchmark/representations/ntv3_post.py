"""NTv3 (InstaDeepAI Nucleotide Transformer v3) locus representations (native_frozen, reference-sequence only, patient-agnostic).

Models: InstaDeepAI/NTv3_650M_post (supervised post-trained: species-conditioned, predicts functional-genomics bigWig tracks;
custom code InstaDeepAI/ntv3_base_model) and, as the within-family unsupervised contrast, InstaDeepAI/NTv3_650M_pre.
Licence: InstaDeep Open Model Licence v1.0 (non-commercial research use; outputs shareable for non-commercial purposes only).
No SVD/PCA/compression is applied anywhere: stores hold the raw model tensors (cast to float16).

Resolution: single nucleotide (output length == input length, 1 bp tokens, A,T,C,G,N). Input length must be a multiple of 128.
Genome build: the post-trained human head uses species token 'human' (assembly hg38 in the official tracks pipeline) = GRCh38.

Tensors (per CpG, read at the cytosine base, 1 bp, no pooling):
  latent     'ntv3_post_latent_native'     = 1536-d 'embedding' (final deconv tower output after skip, before GELU/LM head and before the
                                              bigWig/BED heads), species=human conditioning.  (pre arm 'ntv3_pre_latent_native' = same
                                              tensor of the pre-trained model; no conditioning.)
  functional 'ntv3_post_functional_native' = all 7,362 human bigWig track outputs at that base (softplus head output, raw: the model's
                                              LayerNorm -> Linear -> softplus head applied to the latent row; identical to bigwig_tracks_logits)

Window rule (greedy packing, deterministic). Window W bp (default 65,536). The head is trained on the central keep_target_center_fraction
(0.375) of the window, so only that centre region (24,576 bp) is read. Loci are processed sorted by (chr, pos); a window's centre
region starts at the 0-based position of the first not-yet-covered CpG and covers [c0, c0 + 0.375 W); window start = c0 - 0.3125 W.
Every read base therefore has >= 0.3125 W = 20,480 bp of input context on each side. Out-of-chromosome input is N (token 10);
affected loci are counted. Orientation: forward strand only, no reverse-complement averaging.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

POST_ID = "InstaDeepAI/NTv3_650M_post"
PRE_ID = "InstaDeepAI/NTv3_650M_pre"
CODE_ID = "InstaDeepAI/ntv3_base_model"
# v2 (revised, 2026-09-23): pre = backbone, post = 1 Mb tracks specialist; 1024-d decoder 'embedding', modelling code in the pretrained repo
V2_PRE_ID = "InstaDeepAI/NTv3_pretrained"
V2_POST_ID = "InstaDeepAI/NTv3_tracks_1mb"
V2_WINDOW = 1_048_576
V2_LATENT_DIM = 1024
GENOME_BUILD = "GRCh38"
SPECIES = "human"
WINDOW = 65_536
CENTER_FRACTION = 0.375
LATENT_DIM = 1536
N_TRACKS = 7362
FP16_MAX = 65000.0

# vocab.json: A=6 T=7 C=8 G=9 N=10. LUT maps ASCII -> token id (non-ACGT incl. IUPAC -> N)
TOK_N = 10
_LUT = np.full(256, TOK_N, np.uint8)
for _b, _t in zip(b"ACGT", (6, 8, 9, 7)):
    _LUT[_b] = _LUT[_b + 32] = _t
_C, _G = 8, 9  # token ids


def build_lut(upper_ids: dict, lower_ids: dict | None = None) -> np.ndarray:
    """ASCII -> token id; upper_ids {'A':..,'C':..,'G':..,'T':..,'N':..}; lower_ids (soft-masked vocab) or None (lowercase -> uppercase id)."""
    lut = np.full(256, upper_ids["N"], np.uint8)
    for b in "ACGT":
        lut[ord(b)] = upper_ids[b]
        lut[ord(b.lower())] = (lower_ids or upper_ids)[b]
    lut[ord("n")] = (lower_ids or upper_ids)["N"]
    return lut


def wait_for_free_gpu(min_free_mib: int, poll_s: int = 60, max_wait_s: int = 48 * 3600, log=print) -> None:
    """Block until >= min_free_mib MiB are free on the current CUDA device (shared GPU: wait instead of OOM-ing others)."""
    import time

    import torch
    t0 = time.time()
    while (free := torch.cuda.mem_get_info()[0] / 2**20) < min_free_mib:
        if time.time() - t0 > max_wait_s:
            raise TimeoutError(f"GPU free memory {free:.0f} MiB < {min_free_mib} MiB after {max_wait_s} s")
        log(f"waiting for GPU memory: {free:.0f} MiB free < {min_free_mib} MiB")
        time.sleep(poll_s)


def center_len(window: int = WINDOW) -> int:
    return int(window * CENTER_FRACTION)


def margin(window: int = WINDOW) -> int:
    return (window - center_len(window)) // 2


def prepare_table(cpg_table: pd.DataFrame) -> pd.DataFrame:
    t = cpg_table[["cpg_idx", "chr", "pos"]].copy()
    if t.cpg_idx.duplicated().any():
        raise ValueError("duplicate cpg_idx in cpg_table")
    if t.isna().any().any():
        raise ValueError("missing chr/pos in cpg_table")  # missing loci fail explicitly, never silently dropped
    return t.sort_values(["chr", "pos"], kind="mergesort").reset_index(drop=True)


def plan_windows(chrom: np.ndarray, pos1: np.ndarray, window: int = WINDOW) -> list[tuple[int, int, int]]:
    """Greedy deterministic packing of sorted rows -> [(row_start, row_end, centre_start_0based)]."""
    cl = center_len(window)
    out, n, i = [], len(pos1), 0
    while i < n:
        j = i
        c0 = int(pos1[i]) - 1
        while j < n and chrom[j] == chrom[i] and pos1[j] - 1 < c0 + cl:
            j += 1
        out.append((i, j, c0))
        i = j
    return out


def window_start(c0: int, window: int = WINDOW) -> int:
    return c0 - margin(window)


def fetch_tokens(fasta, chrom: str, start: int, length: int, lut: np.ndarray = _LUT) -> tuple[np.ndarray, int]:
    """uint8 token ids for [start, start+length) with N padding outside the chromosome. Returns (tokens, n_padded)."""
    L = len(fasta[chrom])
    a, b = max(start, 0), min(start + length, L)
    out = np.full(length, lut[ord("N")], np.uint8)
    if b > a:
        out[a - start : b - start] = lut[np.frombuffer(str(fasta[chrom][a:b]).encode(), np.uint8)]
    return out, length - max(b - a, 0)


def _pkg_version(name: str) -> str:
    from importlib.metadata import version
    try:
        return version(name)
    except Exception:  # pragma: no cover
        return "unknown"


def load_model(variant: str = "post", device: str = "cuda"):
    """Return (fn, info). fn(tokens int [B, L] numpy, rows list[np.ndarray]) -> (latent float32 [n,1536], functional float32 [n,7362] | None).

    The remote modeling code is imported directly from the cached ntv3_base_model snapshot (transformers 4.46 cannot resolve its
    try/except relative imports through trust_remote_code)."""
    import sys

    import torch
    from huggingface_hub import snapshot_download

    code_dir = Path(snapshot_download(CODE_ID, allow_patterns=["*.py"]))
    sys.path.insert(0, str(code_dir))
    ckpt = POST_ID if variant == "post" else PRE_ID
    ckpt_dir = Path(snapshot_download(ckpt, allow_patterns=["*.json", "*.safetensors", "*.md", "*.py"]))
    if variant == "post":
        import configuration_ntv3_posttrained as C
        import modeling_ntv3_posttrained as M
        cfg = C.NTv3PostTrainedConfig.from_pretrained(ckpt)
        model = M.NTv3PostTrained.from_pretrained(ckpt, config=cfg)
    else:
        import configuration_ntv3_pretrained as C
        import modeling_ntv3_pretrained as M
        cfg = C.Ntv3PreTrainedConfig.from_pretrained(ckpt)
        cfg.deconv_layers_to_save = (cfg.num_downsamples,)  # outs['embeddings_deconv_7'] = final deconv output (B, C, L)
        model = M.NTv3PreTrained.from_pretrained(ckpt, config=cfg)
    model = model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    info = {"checkpoint": ckpt, "checkpoint_revision": ckpt_dir.name, "code_repo": CODE_ID, "code_revision": code_dir.name,
            "torch_version": str(torch.__version__), "transformers_version": _pkg_version("transformers"),
            "inference_dtype": "float32 (TF32 disabled)"}
    if variant == "post":
        sid = model.encode_species([SPECIES]).to(device)
        head_idx = int(sid[0]) - cfg.num_species_special_tokens
        head = model.core.bigwig_head.species_heads[head_idx]
        info.update(species=SPECIES, species_token_id=int(sid[0]), n_human_tracks=len(cfg.bigwigs_per_species[SPECIES]))
        assert info["n_human_tracks"] == N_TRACKS

    @torch.no_grad()
    def fn(tokens: np.ndarray, rows: list[np.ndarray]):
        x = torch.from_numpy(tokens.astype(np.int64)).to(device)
        if variant == "post":
            outs = M.DiscreteConditionedNTv3PreTrainedCore.forward(model.core, input_ids=x, condition_ids=[sid.expand(x.shape[0])])
            emb = outs["embedding"]  # (B, L, C)
        else:
            outs = model.core(input_ids=x)
            emb = outs[f"embeddings_deconv_{cfg.num_downsamples}"].permute(0, 2, 1)
        lat = torch.cat([emb[i, torch.as_tensor(r, device=device)] for i, r in enumerate(rows)], 0)
        fun = head(lat).float().cpu().numpy() if variant == "post" else None
        return lat.float().cpu().numpy(), fun

    fn.model = model  # exposed for audits / equivalence checks
    return fn, info


def load_model_v2(variant: str, device: str = "cuda", dtype: str = "float32", tracks: bool = False):
    """v2 checkpoints through AutoModel(trust_remote_code), per the model cards. variant 'v2_pre' | 'v2_post'.
    Returns (fn, info) like load_model; fn.lut / c_ids / g_ids / latent_dim describe the checkpoint's vocabulary.
    pre: uppercase 11-symbol vocab; post (tracks): soft-masked 16-symbol vocab, species 'human' via conditions_tokens.
    tracks=True (post only): fn also returns the 7,362 human track outputs (softplus) at the read rows: the model's own bigwig head applied to the
    gathered rows (it is position-wise; the rows lie in the cropped centre), so no (393,216 x 7,362) tensor is ever built."""
    import json as _json

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    post = variant == "v2_post"
    assert post or not tracks, "tracks need v2_post"
    repo = V2_POST_ID if post else V2_PRE_ID
    model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    ids = dict(zip("ACGTN", tok.convert_tokens_to_ids(list("ACGTN"))))
    low = dict(zip("ACGTN", tok.convert_tokens_to_ids(list("acgtn")))) if post else None
    assert tok.unk_token_id not in list(ids.values()) + list((low or {}).values()), "vocab lacks a base token"
    lut = build_lut(ids, low)
    cg = (np.array([ids["C"]] + ([low["C"]] if low else [])), np.array([ids["G"]] + ([low["G"]] if low else [])))
    sid, track_table = None, None
    if post:
        meta = _json.load(open(hf_hub_download(repo, "track_metadata.json")))
        sid = int(meta["species_vocabulary"][SPECIES])
        if tracks:  # head output order = bigwigs_per_file_assembly[hg38]
            ids = meta["bigwigs_per_file_assembly"]["hg38"]
            assert len(ids) == N_TRACKS and len(set(ids)) == N_TRACKS
            desc = pd.read_csv(hf_hub_download(repo, "track_descriptions.csv")).set_index("file_id")
            track_table = desc.loc[ids].reset_index()
            track_table.insert(1, "track_mean", meta["track_means_per_file_assembly"]["hg38"])
    ac = dict(device_type=torch.device(device).type, dtype=getattr(torch, dtype), enabled=dtype != "float32")
    one_track = torch.zeros(1, dtype=torch.long, device=device)  # head computed for 1 track only (output unused): no 7,362 x 393,216 tensor

    @torch.no_grad()
    def fn(tokens: np.ndarray, rows: list[np.ndarray]):
        x = torch.from_numpy(tokens.astype(np.int64)).to(device)
        with torch.autocast(**ac):
            if post:  # trunk is not species-conditioned in v2 (enable_trunk_conditioning false): the token only reaches the head
                out = model(input_ids=x, conditions_tokens=[torch.full((x.shape[0],), sid, device=device)], skip_lm_head=True,
                            skip_bed_head=True, track_indices=one_track)
            else:
                out = model(input_ids=x, skip_lm_head=True)
        emb = out["embedding"]  # (B, L, 1024) decoder output
        lat = torch.cat([emb[i, torch.as_tensor(r, device=device)] for i, r in enumerate(rows)], 0)
        fun = None
        if tracks:
            m = model.model
            cond = m.embed_conditions([torch.full((1,), sid, device=device)])
            with torch.autocast(**ac):
                fun = m.bigwig_head(lat[None], cond if m.config.condition_bigwig_head else [], None)[0].float().cpu().numpy()
        return lat.float().cpu().numpy(), fun

    fn.lut, fn.c_ids, fn.g_ids, fn.latent_dim, fn.model, fn.track_table = lut, cg[0], cg[1], V2_LATENT_DIM, model, track_table
    info = {"checkpoint": repo, "code_repo": V2_PRE_ID, "torch_version": str(torch.__version__), "transformers_version": _pkg_version("transformers"),
            "inference_dtype": dtype + (" (TF32 disabled)" if dtype == "float32" else " autocast"), "species": SPECIES if post else "none",
            "species_token_id": sid if post else -1}
    try:  # snapshot directory name = commit sha of the files actually loaded (works offline, e.g. from the bundle's HF cache)
        info["checkpoint_revision"] = Path(hf_hub_download(repo, "config.json")).parent.name
    except Exception:  # pragma: no cover
        info["checkpoint_revision"] = "unknown"
    return fn, info


def dummy_model(variant: str = "post", dim: int = LATENT_DIM) -> tuple[Callable, dict]:
    """Weight-free stand-in for tests: latent = fixed random projection of the +-8 bp one-hot neighbourhood of the read base."""
    rng = np.random.default_rng(0)
    Wl = rng.standard_normal((17 * 5, dim)).astype(np.float32) / 8
    Wf = rng.standard_normal((dim, N_TRACKS)).astype(np.float32) / 40

    def fn(tokens, rows):
        outs = []
        for i, r in enumerate(rows):
            tk = np.pad(tokens[i].astype(np.int64), 8, constant_values=TOK_N)
            nb = np.stack([tk[r + k] for k in range(17)], 1)  # [n, 17] (tk is shifted by 8 so index r+k = position r-8+k)
            oh = (nb[..., None] == np.arange(6, 11)).reshape(len(r), -1).astype(np.float32)
            outs.append(oh @ Wl)
        lat = np.concatenate(outs, 0)
        return lat, (np.log1p(np.exp(lat @ Wf)) if variant.endswith("post") else None)

    fn.latent_dim = dim
    if variant == "v2_post":
        fn.track_table = pd.DataFrame({"file_id": [f"dummy{i}" for i in range(N_TRACKS)], "track_mean": 0.0})
    if variant.startswith("v2_"):  # same vocabularies as the real v2 tokenizers (vocab.json): pre uppercase only, post soft-masked
        up, lo = dict(A=6, T=7, C=8, G=9, N=10), dict(A=11, T=12, C=13, G=14, N=15)
        fn.lut = build_lut(up, lo if variant == "v2_post" else None)
        fn.c_ids, fn.g_ids = (np.array([8, 13]), np.array([9, 14])) if variant == "v2_post" else (np.array([8]), np.array([9]))
    return fn, {"checkpoint": "dummy", "checkpoint_revision": "none", "inference_dtype": "float32"}


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def extract_locus_representation(cpg_table: pd.DataFrame, fasta, config: dict) -> dict:
    """Stream greedy-packed NTv3 windows into chunked float16 HDF5 stores.

    config: variant ('post'|'pre'), output_latent (Path), output_functional (Path, post only, or v2_post with save_tracks), window (65536), batch_windows (1),
            device, model ((fn, info) for tests), max_motif_mismatch_frac (0.05), log. Never holds N x D in RAM.
    v2 variants are resumable: every `shard_windows` (50) windows are written atomically to <output_latent>.parts/part_*.npz and a
    rerun with the same arguments skips finished shards; the final HDF5 is assembled from the shards (then they are deleted).
    """
    log = config.get("log", lambda *_: None)
    variant = config.get("variant", "post")
    window = int(config.get("window", WINDOW))
    assert window % 128 == 0
    t = prepare_table(cpg_table)
    n = len(t)
    v2 = variant.startswith("v2_")
    assert not v2 or int(config.get("batch_windows", 1)) == 1, "v2 shards assume one window per forward"
    save_tracks = bool(config.get("save_tracks", False))
    assert not save_tracks or variant == "v2_post", "save_tracks is for v2_post"
    fn, info = config.get("model") or (load_model_v2(variant, config.get("device", "cuda"), config.get("dtype", "float32"), save_tracks) if v2
                                       else load_model(variant, config.get("device", "cuda")))
    lut, c_ids, g_ids = getattr(fn, "lut", _LUT), getattr(fn, "c_ids", [_C]), getattr(fn, "g_ids", [_G])
    ldim = getattr(fn, "latent_dim", LATENT_DIM)
    bw = int(config.get("batch_windows", 1))
    kinds_all = {"latent": ldim, "functional": N_TRACKS}
    kinds = ["latent", "functional"] if variant == "post" or save_tracks else ["latent"]
    outs = {k: Path(config[f"output_{k}"]) for k in kinds}
    tmps = {k: p.with_suffix(".tmp.h5") for k, p in outs.items()}
    for p in outs.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise FileExistsError(f"{p} exists; refusing to overwrite")
    parts = outs["latent"].parent / (outs["latent"].name + ".parts") if v2 else None
    handles = {k: h5py.File(tmps[k], "w") for k in kinds}
    dsets = {}
    for k, h in handles.items():
        h.create_dataset("cpg_idx", data=t.cpg_idx.to_numpy(np.int64))
        h.create_dataset("chromosome", data=t["chr"].to_numpy().astype("S8"))
        h.create_dataset("coordinate", data=t["pos"].to_numpy(np.int64))
        dsets[k] = h.create_dataset("embedding", shape=(n, kinds_all[k]), dtype="float16", chunks=(min(1024, n), kinds_all[k]))
    pos = t["pos"].to_numpy(np.int64)
    chrom = t["chr"].to_numpy()
    plan = plan_windows(chrom, pos, window)
    n_win, n_padded_windows, n_padded_loci, n_motif_bad, n_done = len(plan), 0, 0, 0, 0
    mg = margin(window)
    peak: dict = {}
    if v2:
        S = int(config.get("shard_windows", 50))
        ident = dict(n=int(n), window=window, checkpoint=info["checkpoint"], dtype=config.get("dtype", "float32"), shard_windows=S, save_tracks=save_tracks,
                     cpg_sha=hashlib.sha1(t.cpg_idx.to_numpy(np.int64).tobytes() + pos.tobytes()).hexdigest())
        parts.mkdir(parents=True, exist_ok=True)
        if (parts / "ident.json").exists():
            if json.loads((parts / "ident.json").read_text()) != ident:
                raise RuntimeError(f"{parts} belongs to a different run (registry/window/checkpoint/dtype/shard size): delete it or change --out")
        else:
            (parts / "ident.json").write_text(json.dumps(ident))
        for pf in parts.glob("part_*.npz"):  # stats of finished shards
            with np.load(pf) as z:
                n_motif_bad += int(z["stats"][0]); n_padded_windows += int(z["stats"][1]); n_padded_loci += int(z["stats"][2]); n_done += int(z["hi"] - z["lo"])
        buf, snap = [], (n_motif_bad, n_padded_windows, n_padded_loci)
    t_start = time.time()
    for b0 in range(0, n_win, bw):
        if v2:
            if (parts / f"part_{b0 // S:05d}.npz").exists():
                continue
        X, rows, spans = [], [], []
        for (a, e, c0) in plan[b0 : b0 + bw]:
            start = window_start(c0, window)
            tok, npad = fetch_tokens(fasta, chrom[a], start, window, lut)
            p0 = pos[a:e] - 1
            off = p0 - start  # index of the cytosine in the window
            assert off.min() >= mg and off.max() < window - mg, "window rule violated"
            base = tok[off]
            nxt = tok[np.minimum(off + 1, window - 1)]
            prv = tok[off - 1]
            ok = (np.isin(base, c_ids) & np.isin(nxt, g_ids)) | (np.isin(base, g_ids) & np.isin(prv, c_ids))
            n_motif_bad += int((~ok).sum())
            if npad:
                n_padded_windows += 1
                n_padded_loci += int(e - a)
            X.append(tok)
            rows.append(off)
            spans.append((a, e))
        lat, fun = fn(np.stack(X), rows)
        if v2 and not save_tracks:
            fun = None
        bad = not np.isfinite(lat).all() or (fun is not None and not np.isfinite(fun).all())
        if bad:
            raise FloatingPointError(f"non-finite NTv3 output in window batch starting at window {b0}")
        mx = max(np.abs(lat).max(), np.abs(fun).max() if fun is not None else 0.0)
        if mx > FP16_MAX:
            raise FloatingPointError("value exceeds float16 range")
        r = 0
        for a, e in spans:
            if v2:
                buf.append((a, e, lat[r : r + e - a].astype(np.float16), None if fun is None else fun[r : r + e - a].astype(np.float16)))
            else:
                dsets["latent"][a:e] = lat[r : r + e - a].astype(np.float16)
            if fun is not None and not v2:
                dsets["functional"][a:e] = fun[r : r + e - a].astype(np.float16)
            r += e - a
        n_done += r
        if v2 and ((b0 + bw) // S != b0 // S or b0 + bw >= n_win):  # last window of a shard: atomic write
            tmp = parts / f"part_{b0 // S:05d}.tmp"
            with open(tmp, "wb") as f:
                np.savez(f, lo=buf[0][0], hi=buf[-1][1], emb=np.concatenate([x[2] for x in buf]),
                         **({"fun": np.concatenate([x[3] for x in buf])} if save_tracks else {}),
                         stats=np.array([n_motif_bad - snap[0], n_padded_windows - snap[1], n_padded_loci - snap[2]]))
            os.replace(tmp, parts / f"part_{b0 // S:05d}.npz")
            buf, snap = [], (n_motif_bad, n_padded_windows, n_padded_loci)
        if not peak:
            try:
                import torch
                peak["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            except Exception:
                pass
            import resource
            peak["cpu_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            log(f"first batch done ({time.time() - t_start:.0f} s incl. warm-up); peak {peak}")
        if (b0 // bw) % 200 == 0:
            log(f"{n_done}/{n} loci, {min(b0 + bw, n_win)}/{n_win} windows, motif_bad={n_motif_bad}, {time.time() - t_start:.0f} s elapsed")
    if v2:  # assemble the store from the shards (all windows are covered: a shard missing here would leave zero rows)
        covered = 0
        for pf in sorted(parts.glob("part_*.npz")):
            with np.load(pf) as z:
                dsets["latent"][int(z["lo"]) : int(z["hi"])] = z["emb"]; covered += int(z["hi"] - z["lo"])
                if save_tracks:
                    dsets["functional"][int(z["lo"]) : int(z["hi"])] = z["fun"]
        if covered != n:
            raise RuntimeError(f"shards cover {covered}/{n} loci")
    bad_frac = n_motif_bad / max(n, 1)
    if bad_frac > config.get("max_motif_mismatch_frac", 0.05):
        for h in handles.values():
            h.close()
        raise RuntimeError(f"coordinate audit failed: {n_motif_bad}/{n} CpG motif mismatches (genome build/offset problem)")
    meta_common = dict(
        n_loci=int(n), genome_build=GENOME_BUILD, source=info["checkpoint"], fasta=str(config.get("fasta_id", "")), context_length=window, resolution_bp=1,
        read_region_bp=center_len(window), min_context_each_side_bp=mg,
        coordinate_convention="1-based position of CpG cytosine; read at that single base (0-based index pos-1)",
        pooling_rule="no pooling: value at the single base of the cytosine (1 bp resolution)",
        orientation="forward (+) strand only; no reverse-complement averaging",
        window_rule=f"greedy packing; centre region [c0, c0+{center_len(window)}) read, c0 = first uncovered CpG; >= {mg} bp context each side",
        padding="N token outside chromosome", dtype="float16", n_missing=0, n_windows=int(n_win),
        n_windows_with_padding=int(n_padded_windows), n_loci_in_padded_windows=int(n_padded_loci), n_motif_mismatch=int(n_motif_bad),
        patient_specific=False, compression="none (raw native tensor)", locus_fit_scope="external_pretrained",
        supervision=("supervised_multimodal_functional_genomics" if variant.endswith("post") else "self_supervised_sequence_only"),
        **dict(info),
    )
    desc = {
        "latent": dict(representation=f"ntv3_{variant}" if v2 else f"ntv3_{variant}_latent_native", native_dim=ldim,
                       extraction_mode=f"final deconv-tower embedding ({ldim}-d, 'embedding' output) before LM/bigWig/BED heads, at the CpG base"
                       + (", no species conditioning of the trunk (human token reaches only the skipped head)" if v2 and variant.endswith("post")
                          else ", species=human conditioning" if variant.endswith("post") else ", no conditioning")),
        "functional": dict(representation="ntv3_v2_post_tracks" if v2 else "ntv3_post_functional_native", native_dim=N_TRACKS,
                           extraction_mode="all 7362 human bigWig track outputs (softplus head on the latent), raw, at the CpG base"
                           + ("; head applied to the gathered CpG rows (position-wise, rows inside the cropped centre); columns = track_id / <store>.tracks.csv" if v2 else "")),
    }
    summary = {"peak": peak, "n_windows": n_win, "n_windows_with_padding": n_padded_windows, "n_loci_in_padded_windows": n_padded_loci,
               "n_motif_mismatch": n_motif_bad, "n_loci": n}
    tt = getattr(fn, "track_table", None)
    if v2 and save_tracks:
        assert tt is not None and len(tt) == N_TRACKS
        handles["functional"].create_dataset("track_id", data=tt["file_id"].astype("S32").to_numpy())
        tt.to_csv(str(outs["functional"]) + ".tracks.csv", index=False)
    for k in outs:
        meta = {**meta_common, **desc[k], "created_utc": datetime.now(timezone.utc).isoformat()}
        handles[k].attrs.update({a: (v if v is not None else "") for a, v in meta.items()})
        handles[k].close()
        tmps[k].replace(outs[k])
        meta["sha256"] = sha256_file(outs[k])
        outs[k].with_suffix(outs[k].suffix + ".json").write_text(json.dumps(meta, indent=2, default=str))
        summary[f"sha256_{k}"] = meta["sha256"]
    if v2:
        shutil.rmtree(parts)
    return summary
