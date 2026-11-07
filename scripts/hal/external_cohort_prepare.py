#!/usr/bin/env python3
"""Build an external reconstruction dataset (patient split, locus protocol, re-keyed matrix) for an independent 450K cohort. Data only.

Generalised on 2026-10-23 from external_gse55763_prepare.py (run from the benchmark repo root on hal:
PYTHONPATH=src python scripts/hal/external_cohort_prepare.py --cohort gse90496). Identical rules, except the split strata, which are
cohort-specific and fixed here before any model is trained:
  gse55763  sex x age tercile (unchanged)
  gse90496  methylation class (Capper et al. 2018, 91 classes); split unit = GEO sample (one sample per case in the reference set)
Outputs (new paths only; refuses to overwrite):
  data/processed/<ACC>_external/{methylation.h5, phenotypes.parquet, cpg_mapping_external.parquet,
                                  patients_external_<cohort>_v1.npz, loci_seen_external_<cohort>_v1.npz, train_locus_var.npz}
  outputs/external_<cohort>_v1/protocol/{split.csv, mapping_manifest.json, split_manifest.json, dataset.yaml}
Locus universe = benchmark loci found at the same (chr, pos) AND finite in >= 90% of the TRAIN samples (train rows only). NaN kept.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from cpg_repr_benchmark.external.io import sha256_file, write_json_new
from cpg_repr_benchmark.external.mapping import exact_coordinate_join
from cpg_repr_benchmark.external.split import age_tercile_thresholds, age_terciles, stratified_split

REPO = Path(__file__).resolve().parents[2]
SEED = 20260925
LOCUS_SEED = 17001
SPLITS = ("train", "validation", "test")
COHORTS = {
    "gse55763": {"acc": "GSE55763", "platform": "Illumina HumanMethylation450 BeadChip", "sample_type": "peripheral blood"},
    "gse90496": {"acc": "GSE90496", "platform": "Illumina HumanMethylation450 BeadChip",
                 "sample_type": "central nervous system tumours (Capper et al. 2018 reference set)"},
}


def build_split_table(pheno: pd.DataFrame, cohort: str, seed: int = SEED):
    t = pheno.copy()
    if cohort == "gse55763":
        thr = age_tercile_thresholds(t["age"].to_numpy())
        t["age_tercile"] = age_terciles(t["age"].to_numpy(), thr)
        t["stratum"] = t["sex"].astype(str) + "_T" + t["age_tercile"].astype(str)
        rule = {"stratification": "sex x age tercile", "thresholds_q1_q2": list(thr)}
    elif cohort == "gse90496":
        t["stratum"] = t["methylation_class"].astype(str)
        rule = {"stratification": "methylation class (Capper et al. 2018)", "n_strata": int(t["stratum"].nunique())}
    else:
        raise SystemExit(f"unknown cohort {cohort}")
    t["split"] = stratified_split(t["subject_id"].astype(str).tolist(), t["stratum"].tolist(), seed)
    return t, rule


def diagnostics(t: pd.DataFrame) -> dict:
    out = {"strata_table": {}, "min_stratum_size": int(t.groupby("stratum").size().min())}
    for s, g in t.groupby("stratum"):
        out["strata_table"][s] = {"total": len(g), **{sp: int((g["split"] == sp).sum()) for sp in SPLITS}}
    for col in ("material", "sex"):
        if col in t:
            out[col] = {sp: {k: int(v) for k, v in t[t["split"] == sp][col].value_counts().sort_index().items()} for sp in SPLITS}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=sorted(COHORTS))
    ap.add_argument("--src-dir", type=Path, default=None)
    ap.add_argument("--registry", type=Path, default=REPO / "data/cpg/registries/array_cpg_map.parquet")
    ap.add_argument("--tcga-matrix", type=Path, default=REPO / "data/methylation/tcga_array_official_full.h5",
                    help="only /cpg_idx is read (axis check); no beta is read")
    ap.add_argument("--loci-seen", type=Path, default=REPO / "outputs/encode_atlas_v1/loci_seen.npz")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--protocol-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-train-finite-frac", type=float, default=0.90)
    ap.add_argument("--row-block", type=int, default=64)
    ap.add_argument("--skip-tcga-checks", action="store_true", help="tests only: skip the checks against the TCGA matrix axis / loci_seen")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    C = COHORTS[a.cohort]
    NAME = f"external_{a.cohort}_v1"
    a.src_dir = a.src_dir or REPO / f"data/processed/{C['acc']}"
    a.out_dir = a.out_dir or REPO / f"data/processed/{C['acc']}_external"
    a.protocol_dir = a.protocol_dir or REPO / f"outputs/{NAME}/protocol"

    out, prot = a.out_dir, a.protocol_dir
    if not a.dry_run:
        for d in (out, prot):
            if d.exists() and any(d.iterdir()):
                raise SystemExit(f"{d} is not empty; refusing to overwrite")
        out.mkdir(parents=True, exist_ok=True)
        prot.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    src_h5 = a.src_dir / "methylation.h5"
    chk: dict[str, object] = {}

    # ---- benchmark universe ---------------------------------------------------------------------------
    reg = pd.read_parquet(a.registry).sort_values("raw_cpg_row").reset_index(drop=True)
    assert reg["cpg_idx"].is_unique and (reg["raw_cpg_row"].to_numpy() == np.arange(len(reg))).all()
    n_universe = len(reg)
    if not a.skip_tcga_checks:
        with h5py.File(a.tcga_matrix, "r") as g:
            tcga_axis = np.asarray(g["cpg_idx"][:], dtype=np.int64)
        seen = np.load(a.loci_seen)["train_cpg_idx"]
        chk["registry_order_equals_tcga_matrix_axis"] = bool(np.array_equal(tcga_axis, reg["cpg_idx"].to_numpy()))
        chk["registry_equals_loci_seen_universe"] = bool(np.array_equal(np.sort(tcga_axis), np.sort(seen)))
        assert all(chk.values()), chk

    # ---- cohort axes and exact (chr, pos) join --------------------------------------------------------
    with h5py.File(src_h5, "r") as f:
        dec = lambda v: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v])  # noqa: E731
        chrom, pos = dec(f["chrom"][:]), np.asarray(f["pos"][:], dtype=np.int64)
        src_cpg_idx = np.asarray(f["cpg_idx"][:], dtype=np.int64)
        names = list(dec(f["sample_name"][:]))
        n_samples, n_src = f["beta"].shape
    assert len(set(names)) == len(names) == n_samples
    urows, ccols, unmapped = exact_coordinate_join(reg["chr"], reg["pos"], chrom, pos)
    chrnum = np.array([int(c[3:]) for c in chrom[ccols]])
    chk["source_cpg_idx_equals_chrom_1e9_plus_pos"] = bool(np.array_equal(src_cpg_idx[ccols], chrnum * 1_000_000_000 + pos[ccols]))
    chk["n_mapped_plus_unmapped_equals_universe"] = bool(len(urows) + len(unmapped) == n_universe)
    assert all(chk.values()), chk
    new_ids_all = reg["cpg_idx"].to_numpy()[urows].astype(np.int64)

    # ---- phenotypes and split (metadata only) -----------------------------------------------------------
    ph = pd.read_parquet(a.src_dir / "phenotypes.parquet").reset_index(drop=True)
    chk["phenotype_rows_follow_matrix_axis"] = bool(ph["sample_name"].tolist() == names)
    pheno = pd.DataFrame({"row": np.arange(len(ph), dtype=np.int64), "sample_name": ph["sample_name"],
                          "subject_id": ph["sample_name"].astype(str),   # one array per individual/case (GEO accession is the unique key)
                          "matrix_column": ph["matrix_column"]})
    if a.cohort == "gse55763":
        chk["sex_age_complete"] = bool(ph["gender"].isin(["M", "F"]).all() and ph["age"].notna().all())
        pheno["sex"], pheno["age"] = ph["gender"], ph["age"].astype(float)
    else:
        chk["class_complete"] = bool(ph["methylation class"].notna().all() and (ph["methylation class"].str.len() > 0).all())
        pheno["methylation_class"], pheno["material"] = ph["methylation class"], ph["material"]
    assert all(chk.values()), chk
    t, rule = build_split_table(pheno, a.cohort, a.seed)
    n = len(t)
    n_val = n_test = int(np.floor(0.1 * n + 0.5))
    counts = {sp: int((t["split"] == sp).sum()) for sp in SPLITS}
    assert counts == {"train": n - n_val - n_test, "validation": n_val, "test": n_test}, counts
    rows = {sp: np.sort(t.index[t["split"] == sp].to_numpy().astype(np.int64)) for sp in SPLITS}
    train_rows = rows["train"]
    print("split", counts, rule, flush=True)

    # ---- locus filter on TRAIN subjects only; per-locus train mean/variance --------------------------------
    nu = len(ccols)
    cnt = np.zeros(nu, dtype=np.int64)
    s1 = np.zeros(nu, dtype=np.float64)
    s2 = np.zeros(nu, dtype=np.float64)
    with h5py.File(src_h5, "r") as f:
        for r0 in range(0, len(train_rows), a.row_block):
            sel = train_rows[r0:r0 + a.row_block]
            blk = np.asarray(f["beta"][sel[0]:sel[-1] + 1, :], dtype=np.float32)[sel - sel[0]][:, ccols].astype(np.float64)
            fin = np.isfinite(blk)
            cnt += fin.sum(0)
            blk0 = np.where(fin, blk, 0.0)
            s1 += blk0.sum(0)
            s2 += (blk0 ** 2).sum(0)
    frac = cnt / len(train_rows)
    keep = frac >= a.min_train_finite_frac
    n_keep = int(keep.sum())
    mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), np.nan)
    var = np.where(cnt > 1, (s2 - cnt * mean ** 2) / np.maximum(cnt - 1, 1), np.nan)
    print(f"universe {n_universe}; mapped {nu}; kept {n_keep} (finite in >= {a.min_train_finite_frac:.0%} of {len(train_rows)} train subjects); "
          f"dropped for coverage {int((~keep).sum())}; absent from the array {len(unmapped)}", flush=True)
    summary = {"n_universe": n_universe, "n_mapped": nu, "n_kept": n_keep, "n_dropped_low_coverage": int((~keep).sum()),
               "n_unmapped": int(len(unmapped)), "counts": counts, "threshold": a.min_train_finite_frac,
               "finite_frac_train_quantiles": {str(q): float(np.quantile(frac, q)) for q in (0.001, 0.01, 0.05, 0.5)}}
    if a.dry_run:
        print(json.dumps(summary, indent=1))
        return

    kcols = ccols[keep]
    kids = new_ids_all[keep]
    ph_out = t[[c for c in ("row", "sample_name", "subject_id", "sex", "age", "age_tercile", "methylation_class", "material",
                            "stratum", "split", "matrix_column") if c in t]]
    ph_out.to_parquet(out / "phenotypes.parquet", index=False)
    ph_out.to_csv(prot / "split.csv", index=False)

    # ---- matrix: all subjects, kept loci, values copied bit for bit ---------------------------------------
    h5_path = out / "methylation.h5"
    n_nan = n_oor = 0
    with h5py.File(src_h5, "r") as f, h5py.File(h5_path, "w") as o:
        dst = o.create_dataset("beta", shape=(n_samples, n_keep), dtype="float32", chunks=(1, min(8192, n_keep)))
        for r0 in range(0, n_samples, a.row_block):
            r1 = min(r0 + a.row_block, n_samples)
            blk = np.asarray(f["beta"][r0:r1, :], dtype=np.float32)[:, kcols]
            n_nan += int(np.isnan(blk).sum())
            n_oor += int(((blk < 0) | (blk > 1)).sum())
            dst[r0:r1, :] = blk
        o.create_dataset("cpg_idx", data=kids)
        o.create_dataset("sample_name", data=np.asarray(names, dtype=object), dtype=h5py.string_dtype())
        o.create_dataset("chrom", data=np.asarray(chrom[kcols], dtype=object), dtype=h5py.string_dtype())
        o.create_dataset("pos", data=pos[kcols])
        o.create_dataset("source_cpg_idx", data=src_cpg_idx[kcols])
        o.attrs.update({"cpg_namespace": "MethylProphet_global_cpg_idx", "source": f"{C['acc']} (data/processed/{C['acc']}) re-keyed",
                        "reference_build": "GRCh38", "coordinate_convention": "1-based position of CpG cytosine",
                        "beta_values": "untouched copy (no renormalisation, no clipping, NaN kept)"})
    ok = True
    with h5py.File(src_h5, "r") as f, h5py.File(h5_path, "r") as o:
        for r0 in range(0, n_samples, a.row_block):
            r1 = min(r0 + a.row_block, n_samples)
            x = np.asarray(f["beta"][r0:r1, :], dtype=np.float32)[:, kcols]
            ok &= bool(np.array_equal(x.view(np.uint32), np.asarray(o["beta"][r0:r1, :]).view(np.uint32)))
    chk["written_beta_bitwise_equal_source"] = ok
    chk["beta_in_0_1"] = n_oor == 0
    try:
        from cpg_repr_benchmark.data.methylation import read_axis   # the runner's own axis validator
        rid, rnames = read_axis(h5_path)
        chk["runner_read_axis_ok"] = bool(len(rid) == n_keep and rnames == names)
    except ImportError:
        chk["runner_read_axis_ok"] = "not_checked (module not importable here)"
    assert all(v is True or isinstance(v, str) for v in chk.values()) and ok, chk

    # ---- protocols -----------------------------------------------------------------------------------
    pat_npz = out / f"patients_{NAME}.npz"
    np.savez_compressed(pat_npz, **rows, sample_names=np.asarray(names, dtype=str), seed=np.asarray(a.seed, dtype=np.int64))
    joined = np.sort(np.concatenate(list(rows.values())))
    assert np.array_equal(joined, np.arange(n)), "patient protocol must partition the sample axis"
    loc_npz = out / f"loci_seen_{NAME}.npz"
    np.savez_compressed(loc_npz, train_cpg_idx=np.sort(kids), heldout_cpg_idx=np.asarray([], dtype=np.int64),
                        seed=np.asarray(LOCUS_SEED, dtype=np.int64), heldout_fraction=np.asarray(0.0, dtype=np.float64))
    np.savez_compressed(out / "train_locus_var.npz", var=var[keep].astype(np.float32), cpg_idx=kids,
                        mean=mean[keep].astype(np.float32), n_train=np.asarray(len(train_rows)))

    status = np.full(n_universe, "unmapped_absent_from_cohort_array", dtype=object)
    status[urows] = np.where(keep, "kept", "dropped_low_train_coverage")
    fin_frac = np.full(n_universe, np.nan)
    fin_frac[urows] = frac
    pd.DataFrame({"universe_row": np.arange(n_universe), "cpg_idx": reg["cpg_idx"], "chr": reg["chr"], "pos": reg["pos"],
                  "status": status, "finite_frac_train": fin_frac}).to_parquet(out / "cpg_mapping_external.parquet", index=False)

    ds = {"name": NAME, "accession": C["acc"], "platform": C["platform"], "sample_type": C["sample_type"],
          "methylation_h5": str(h5_path.relative_to(REPO)) if h5_path.is_relative_to(REPO) else str(h5_path),
          "cpg_registry": "data/cpg/registries/array_cpg_map.parquet",
          "patient_protocol": str(pat_npz.relative_to(REPO)) if pat_npz.is_relative_to(REPO) else str(pat_npz),
          "patient_split_seed": a.seed, "patient_split": [0.8, 0.1, 0.1],
          "locus_protocol": str(loc_npz.relative_to(REPO)) if loc_npz.is_relative_to(REPO) else str(loc_npz),
          "locus_split": {"heldout_fraction": 0.0, "seed": LOCUS_SEED},
          "train_locus_var": str((out / "train_locus_var.npz").relative_to(REPO)) if out.is_relative_to(REPO) else str(out / "train_locus_var.npz")}
    import yaml
    (prot / "dataset.yaml").write_text(yaml.safe_dump(ds, sort_keys=False))

    write_json_new(prot / "split_manifest.json", {
        "schema": f"{NAME}_split_manifest/1", "seed": a.seed, "unit": "individual / case (one array per unit)",
        "fractions": [0.8, 0.1, 0.1], "rule": rule,
        "counts": counts, "diagnostics": diagnostics(t), "overlap_between_splits": 0,
        "sha256": {"patient_protocol_npz": sha256_file(pat_npz), "split_csv": sha256_file(prot / "split.csv")},
        "test_policy": "the test rows are in the protocol file because the loader needs a partition; no test statistic is computed here"})
    write_json_new(prot / "mapping_manifest.json", {
        "schema": f"{NAME}_mapping_manifest/1",
        "id_system": "benchmark/TCGA global cpg_idx; cohort file chrom*1e9+pos (GRCh38, 1-based cytosine), joined on exact (chr,pos)",
        "summary": summary, "locus_rule": f"mapped AND finite in >= {a.min_train_finite_frac:.0%} of the TRAIN subjects (train rows only)",
        "beta": {"n_nan_in_kept_columns": n_nan, "n_out_of_0_1": n_oor, "nan_policy": "kept; masking skips non-finite entries; prior = per-locus train mean over finite values"},
        "checks": chk,
        "cohort": {"n_samples": int(n_samples), "n_source_loci": int(n_src)},
        "sha256": {"input_beta_h5": sha256_file(src_h5), "input_phenotypes": sha256_file(a.src_dir / "phenotypes.parquet"),
                   "input_registry": sha256_file(a.registry), "output_methylation_h5": sha256_file(h5_path),
                   "output_phenotypes_parquet": sha256_file(out / "phenotypes.parquet"),
                   "output_patient_protocol": sha256_file(pat_npz), "output_locus_protocol": sha256_file(loc_npz),
                   "output_train_locus_var": sha256_file(out / "train_locus_var.npz")},
        "runtime_seconds": round(time.time() - t0, 1)})
    print(json.dumps(summary, indent=1))
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
