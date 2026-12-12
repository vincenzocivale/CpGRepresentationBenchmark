"""Cohort-side helpers shared by R18 / R19 / R32 / R33 (state-information analyses; complements state_info_common.py).

  patients(), tumour_types()      patient split of the frozen protocol (7,342 / 918 / 918) and GDC project label per h5 row (TCGA only; "NA" = TARGET unless CPG_TYPES_TARGET=1)
  load_test_predictions()         the 24 frozen runs, seed-averaged TEST predictions at mask 0.50 (same loaders and cell filter as error_anatomy_genomic.py)
  ctx_x_var()                     per h5 column: CpG-island context x tertile of train-patient variance (12 cells, as ctx_x_var of error_anatomy_genomic.py)
  boot_weights(), per_sample()    paired bootstrap over test samples: one draw table shared by every statistic; per-(sample, group) sums
  beta_rows(), type_prior()       streaming read of the TCGA beta matrix (training patients) and per-CpG x tumour-type training mean
  r2_ci_chrom()                   chromosome-bootstrap CI of R2 from per-chromosome sums (identical to S.r2_ci, ~1000x faster)
Read-only on the test predictions; nothing here fits a model.
"""
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd

import state_info_common as S

sys.path.insert(0, str(S.ROOT / "scripts"))
import error_anatomy_genomic as E  # noqa: E402  (module-level code only sets thread env vars)

H5 = S.ROOT / "data/methylation/tcga_array_official_full.h5"
BOOT_SEED = 20261111
CTX_VAR_LABELS = [f"{c} / var {v}" for c in E.CTX_LABELS for v in ("low", "mid", "high")]


def patients():
    z = np.load(S.ROOT / "outputs/encode_atlas_v1/patients.npz")
    return np.sort(z["train"]), np.sort(z["test"])


def tumour_types():
    """GDC project per h5 row (sample_metadata_gdc.csv, all samples resolved). The paper's per-type analyses are TCGA only: TARGET rows are 'NA'
    unless CPG_TYPES_TARGET=1 (then they get their TARGET-xx project)."""
    s = pd.read_csv(S.ROOT / "outputs/encode_atlas_v1/sample_metadata_gdc.csv", keep_default_na=False)
    assert (s.sample_index.to_numpy() == np.arange(len(s))).all()
    t = s.project_gdc.to_numpy(str)
    if os.environ.get("CPG_TYPES_TARGET") != "1":
        t = np.where(np.char.startswith(t, "TARGET"), "NA", t)
    return t


def h5_cpg():
    with h5py.File(H5) as h:
        return h["cpg_idx"][:]


def ctx_x_var(cpg):
    """(group per h5 column in 0..11, labels); group = context*3 + variability tertile (island/shore/shelf/open sea x low/mid/high)."""
    cov = pd.read_parquet(S.ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet").set_index("cpg_idx").loc[cpg]
    var = np.load(S.ROOT / "outputs/genomic_stratified/train_locus_var.npz")["var"]
    assert len(var) == len(cpg)  # shortcut: train_locus_var is taken to be in h5 column order, as error_anatomy_genomic.py does
    ctx = cov["context"].map({"island": 0, "shore": 1, "shelf": 2, "open_sea": 3}).to_numpy().astype(int)
    return ctx * 3 + E.tertile(var), CTX_VAR_LABELS


def load_test_predictions(mask="0.50", arms=None):
    """dict: t, prior (per-CpG train mean), col (h5 column), si (0..nsamp-1), sample (h5 row of the patient), nsamp, P[arm] (seed-mean prediction); entries = finite cells."""
    arms = list(arms or E.ARMS)
    rds, Z, ref = E.run_dirs(S.ROOT), {}, None
    if any(x.startswith("caduceus") for x in arms):   # R36: Caduceus test runs (own freeze manifest, authorised 2026-11-19)
        rds |= {(e["arm"], e["seed"]): S.ROOT / e["run_dir"] for e in json.loads((S.ROOT / "configs/experiments/test_caduceus_v1/freeze_manifest.json").read_text())["runs"].values()}
    if any(x.startswith("ntv3_v2") for x in arms):   # R58: NTv3 2026 test runs (seed 17; own freeze manifest, test read authorised 2026-12-10)
        rds |= {(e["arm"], e["seed"]): S.ROOT / e["run_dir"] for e in json.loads((S.ROOT / "configs/experiments/test_ntv3_v2_v1/freeze_manifest.json").read_text())["runs"].values()}
    if "kmer_composition" in arms:   # R47: k-mer composition test run (seed 17 only; own freeze manifest)
        rds |= {(e["arm"], e["seed"]): S.ROOT / e["run_dir"] for e in json.loads((S.ROOT / "configs/experiments/test_kmer_v1/freeze_manifest.json").read_text())["runs"].values()}
    for arm in arms:
        zs = [E.load(rds[(arm, s)], mask) for s in E.SEEDS if (arm, s) in rds]
        for z in zs[1:]:
            assert np.array_equal(z["sample_index"], zs[0]["sample_index"]) and np.array_equal(z["target_matrix_column"], zs[0]["target_matrix_column"])
        ref = ref or zs[0]
        assert np.array_equal(zs[0]["target_matrix_column"], ref["target_matrix_column"]) and np.allclose(zs[0]["target"], ref["target"], equal_nan=True), arm
        Z[arm] = np.mean([z["prediction"] for z in zs], 0)
    t, pr = ref["target"], ref["prior_prediction"]
    ok = np.isfinite(t) & np.isfinite(pr) & np.all([np.isfinite(p) for p in Z.values()], 0)
    nsamp = t.shape[0]; si = np.broadcast_to(np.arange(nsamp)[:, None], t.shape)[ok]
    return dict(t=t[ok].astype(np.float64), prior=pr[ok].astype(np.float64), col=ref["target_matrix_column"][ok], si=si,
                sample=ref["sample_index"][si], nsamp=nsamp, P={a: p[ok].astype(np.float64) for a, p in Z.items()})


def boot_weights(nsamp, B, seed=BOOT_SEED):
    """(B, nsamp) resample counts over test samples; the same table is used for every statistic (paired bootstrap)."""
    d = np.random.default_rng(seed).integers(0, nsamp, (B, nsamp))
    return np.stack([np.bincount(r, minlength=nsamp) for r in d]).astype(np.float64)


def per_sample(si, group, nsamp, ng, *vals):
    """Per-(sample, group) sums of each array in vals (None = counts): array (nsamp, ng, len(vals))."""
    idx = si * ng + group
    return np.stack([np.bincount(idx, v, nsamp * ng).reshape(nsamp, ng) for v in vals], -1)


def percentile(x, axis=0):
    return np.nanpercentile(x, 2.5, axis=axis), np.nanpercentile(x, 97.5, axis=axis)


# ------------------------------------------------------------------ TCGA beta matrix (training patients)
def beta_rows(rows, cols=None, block=512):
    """Yield (row ids, float32 block) for the sorted h5 rows `rows` (columns `cols` if given): contiguous slabs of the matrix are read and filtered
    (fancy row indexing on this file is 2x slower: chunks are (1, 8192))."""
    rows = np.asarray(rows)
    with h5py.File(H5) as h:
        b = h["beta"]
        for s in range(rows[0], rows[-1] + 1, block):
            r = rows[(rows >= s) & (rows < s + block)]
            if len(r):
                slab = b[s:s + block]
                yield r, (slab[r - s] if cols is None else slab[r - s][:, cols])


def type_prior(train_rows, types, min_obs=3):
    """(type names, prior[nt, n_cpg] float32 = per-CpG mean beta of the training patients of each type, NaN if < min_obs observed, n patients per type)."""
    names = np.array(sorted(set(types[train_rows]) - {"NA"})); ti = np.searchsorted(names, types)
    with h5py.File(H5) as h:
        ncol = h["beta"].shape[1]
    sums, cnt = np.zeros((len(names), ncol)), np.zeros((len(names), ncol), np.int32)
    for r, x in beta_rows(train_rows):
        for k in np.unique(ti[r][types[r] != "NA"]):
            sub = x[(ti[r] == k) & (types[r] == names[k])]; m = np.isfinite(sub)
            sums[k] += np.where(m, sub, 0).sum(0); cnt[k] += m.sum(0)
    prior = np.where(cnt >= min_obs, sums / np.maximum(cnt, 1), np.nan).astype(np.float32)
    return names, prior, np.array([(types[train_rows] == n).sum() for n in names])


# ------------------------------------------------------------------ chromosome bootstrap of R2 from per-chromosome sums
def r2_ci_chrom(bb, y, p, chrom):
    """(point, lo, hi, replicates) of R2 under the shared chromosome bootstrap; same statistic as S.r2_ci (weighted_r2), computed from per-chromosome sums."""
    blk = S.block_index(chrom, bb.names); nb = len(bb.names)
    sums = np.stack([np.bincount(blk, v, nb) for v in (np.ones(len(y)), y, y * y, (y - p) ** 2)], 1)
    def r2(m):
        w, sy, syy, sse = (m @ sums).T if m.ndim == 2 else m @ sums
        return 1 - sse / (syy - sy * sy / w)
    rep = r2(bb.mult); lo, hi = S.percentile_ci(rep)
    return float(r2(np.ones(nb))), lo, hi, rep
