#!/usr/bin/env python3
"""Prepare GSE55763 (whole blood, Illumina 450K, Tsaprouni et al. 2014) in the layout of data/processed/<GSE>/ (written 2026-10-22, v2: pyarrow reader).

Input : GSE55763_normalized_betas.txt.gz (columns alternate: beta, 'Detection Pval'), GSE55763_series_matrix.txt.gz.
Output: <out>/{methylation.h5, phenotypes.parquet, cpg_mapping.parquet, qc.json}
  - one array per subject: samples annotated 'technical replication study' ONLY are dropped (47); those that are also in the
    population study (25) are kept once;
  - values with detection p > 0.01 are set to NaN (same threshold as GSE147221);
  - probe -> GRCh38 locus through the crosswalk of the 450K cohort GSE42861 (same array, same 485,447-locus axis); probes that map to the
    same locus are averaged (nanmean), exactly as in the other cohorts.
v2 reads the 5,400-column text with pyarrow (multithreaded C++ tokenizer, only the needed columns are converted) and assigns the unique-locus
columns directly; v1 (pandas + np.add.at) needed ~8 rows/s.
Usage: python3 prepare_gse55763.py --raw DIR --crosswalk data/processed/GSE42861 --out data/processed/GSE55763 [--threads 8] [--limit-rows N]
  --limit-rows N: smoke test; stops after N probe rows and writes only <out>/smoke_check.npz (no h5).
  python3 prepare_gse55763.py selftest --raw DIR   # compares the pyarrow reader with pandas on the first 300 probe rows
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv

DETP_MAX = 0.01


def parse_series(path: Path) -> pd.DataFrame:
    keep, chars = {}, []
    with gzip.open(path, "rt", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if not row:
                continue
            if row[0] in ("!Sample_title", "!Sample_geo_accession", "!Sample_description"):
                keep[row[0]] = row[1:]
            elif row[0] == "!Sample_characteristics_ch1":
                chars.append(row[1:])
            elif row[0].startswith("!series_matrix_table_begin"):
                break
    n = len(keep["!Sample_geo_accession"])
    df = pd.DataFrame({"sample_name": keep["!Sample_geo_accession"], "geo_title": keep["!Sample_title"],
                       "description": keep.get("!Sample_description", [""] * n)})
    df["matrix_column"] = df["geo_title"].str.extract(r"(\d{10,}_R\d{2}C\d{2})$")[0]
    for c in chars:
        key, _ = c[0].split(":", 1)
        df[key.strip().lower()] = [v.split(":", 1)[1].strip() for v in c]
    df["age"] = pd.to_numeric(df["age"], errors="raise")
    return df


def read_header(beta_path: Path) -> list[str]:
    with gzip.open(beta_path, "rt") as fh:
        return next(csv.reader(fh, delimiter="\t"))


def iter_blocks(beta_path: Path, n_cols: int, beta_cols: list[int], det_cols: list[int], block_mb: int = 64):
    """Yield (probe_ids, B, D) with B, D float32 arrays (rows x samples); B/D columns follow the order of beta_cols/det_cols."""
    names = [f"c{i}" for i in range(n_cols)]
    inc = ["c0"] + [f"c{i}" for i in beta_cols] + [f"c{i}" for i in det_cols]
    types = {f"c{i}": pa.float32() for i in beta_cols + det_cols}
    types["c0"] = pa.string()
    reader = pcsv.open_csv(
        str(beta_path),
        read_options=pcsv.ReadOptions(column_names=names, skip_rows=1, block_size=block_mb << 20, use_threads=True),
        parse_options=pcsv.ParseOptions(delimiter="\t"),
        convert_options=pcsv.ConvertOptions(include_columns=inc, column_types=types, null_values=["NA", "NaN", "nan", ""], strings_can_be_null=True),
    )
    n = len(beta_cols)
    for batch in reader:
        probes = np.array(batch.column(0).to_pylist(), dtype=object)
        cols = [batch.column(1 + j).to_numpy(zero_copy_only=False) for j in range(2 * n)]
        mat = np.stack(cols, axis=1).astype(np.float32, copy=False)
        yield probes, mat[:, :n], mat[:, n:]


def selftest(raw: Path):
    beta_path = raw / "GSE55763_normalized_betas.txt.gz"
    header = read_header(beta_path)
    n_cols = len(header)
    pick = [3, 17, 100, 1000, 2000, 2663]  # arbitrary samples
    beta_cols = [1 + 2 * k for k in pick]
    det_cols = [2 + 2 * k for k in pick]
    got_p, got_b, got_d = [], [], []
    for p, b, d in iter_blocks(beta_path, n_cols, beta_cols, det_cols, block_mb=8):
        got_p.append(p), got_b.append(b), got_d.append(d)
        if sum(len(x) for x in got_p) >= 300:
            break
    probes, B, D = np.concatenate(got_p)[:300], np.vstack(got_b)[:300], np.vstack(got_d)[:300]
    ref = pd.read_csv(beta_path, sep="\t", usecols=[0] + beta_cols + det_cols, nrows=300, na_values=["NA", "NaN", ""], low_memory=False)
    assert (ref.iloc[:, 0].astype(str).to_numpy() == probes.astype(str)).all(), "probe order differs"
    rb = ref[[c for c in ref.columns[1:] if not str(c).startswith("Detection")]].to_numpy(np.float32)
    rd = ref[[c for c in ref.columns[1:] if str(c).startswith("Detection")]].to_numpy(np.float32)
    ok_b = np.allclose(B, rb, equal_nan=True, rtol=1e-6, atol=0)
    ok_d = np.allclose(D, rd, equal_nan=True, rtol=1e-6, atol=0)
    print(f"selftest: rows={len(probes)} beta_equal={ok_b} det_equal={ok_d} nan_beta={int(np.isnan(B).sum())}")
    sys.exit(0 if (ok_b and ok_d) else 1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--raw", required=True)
        selftest(Path(ap.parse_args().raw))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--crosswalk", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--block-mb", type=int, default=64)
    ap.add_argument("--limit-rows", type=int, default=0)
    a = ap.parse_args()
    pa.set_cpu_count(a.threads)
    pa.set_io_thread_count(2)
    raw, cw, out = Path(a.raw), Path(a.crosswalk), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    beta_path = raw / "GSE55763_normalized_betas.txt.gz"

    ph = parse_series(raw / "GSE55763_series_matrix.txt.gz")
    assert ph["matrix_column"].notna().all() and ph["matrix_column"].is_unique, "chip position missing or duplicated"
    header = read_header(beta_path)
    assert header[0] == "ID_REF"
    n_cols = len(header)
    det_idx = list(range(2, n_cols, 2))
    assert n_cols % 2 == 1 and all(header[i] == "Detection Pval" for i in det_idx), "unexpected beta / detection-p alternation"
    names = [header[i] for i in range(1, n_cols, 2)]
    assert len(set(names)) == len(names) and set(names) == set(ph["matrix_column"]), "series matrix and beta header disagree"
    ph["beta_col"] = ph["matrix_column"].map({nm: k for k, nm in enumerate(names)})
    ph["population_study"] = ph["dataset"].str.contains("population study")
    sel = ph[ph["population_study"]].sort_values("beta_col").reset_index(drop=True)
    print(f"{len(ph)} arrays, {len(sel)} kept (population study; {int((~ph.population_study).sum())} technical-replicate-only arrays dropped)", flush=True)
    keep = sel["beta_col"].to_numpy()
    n = len(sel)
    beta_cols = [1 + 2 * int(k) for k in keep]
    det_cols = [2 + 2 * int(k) for k in keep]

    cwm = pd.read_parquet(cw / "cpg_mapping.parquet")
    with h5py.File(cw / "methylation.h5", "r") as h:
        chrom, cpg_idx, posn = h["chrom"][:], h["cpg_idx"][:], h["pos"][:]
        attrs = dict(h.attrs)
    L = len(cpg_idx)
    oc = cwm["output_column"]
    probe_col = {p: int(c) for p, c in zip(cwm["probe_id"], oc) if pd.notna(c)}
    ocv = oc.dropna().astype(int)
    multi_cols = set(ocv[ocv.duplicated(keep=False)].tolist())

    out_beta = np.full((n, L), np.nan, dtype=np.float32)
    multi_rows: dict[int, list[np.ndarray]] = {c: [] for c in multi_cols}
    n_rows = n_unmapped = n_masked = n_vals = 0
    touched: list[np.ndarray] = []
    t0 = time.time()
    nb = 0
    for probes, B, D in iter_blocks(beta_path, n_cols, beta_cols, det_cols, a.block_mb):
        bad = ~np.isfinite(B) | ~(D <= DETP_MAX)
        n_masked += int(bad.sum())
        n_vals += B.size
        B = np.where(bad, np.float32(np.nan), B)
        col = np.fromiter((probe_col.get(p, -1) for p in probes), dtype=np.int64, count=len(probes))
        mapped = col >= 0
        n_unmapped += int((~mapped).sum())
        n_rows += len(probes)
        is_multi = np.fromiter((c in multi_cols for c in col), dtype=bool, count=len(col)) & mapped
        uniq = mapped & ~is_multi
        if uniq.any():
            out_beta[:, col[uniq]] = B[uniq].T
            touched.append(col[uniq])
        for r in np.flatnonzero(is_multi):
            multi_rows[int(col[r])].append(B[r])
            touched.append(col[r:r + 1])
        nb += 1
        if nb % 10 == 0:
            print(f"rows {n_rows} ({time.time() - t0:.0f}s, {n_rows / max(time.time() - t0, 1e-9):.0f} rows/s)", flush=True)
        if a.limit_rows and n_rows >= a.limit_rows:
            break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for c, rows in multi_rows.items():
            if rows:
                out_beta[:, c] = np.nanmean(np.stack(rows, axis=1), axis=1)
    print(f"read {n_rows} probe rows in {time.time() - t0:.0f}s ({n_rows / max(time.time() - t0, 1e-9):.0f} rows/s)", flush=True)

    if a.limit_rows:
        cols = np.unique(np.concatenate(touched))
        np.savez(out / "smoke_check.npz", cols=cols, beta=out_beta[:, cols], samples=sel["sample_name"].to_numpy().astype(str))
        print(f"smoke: {len(cols)} loci filled, finite fraction {np.isfinite(out_beta[:, cols]).mean():.4f}; wrote smoke_check.npz")
        return

    fin = np.isfinite(out_beta)
    qc = {"accession": "GSE55763", "n_arrays_in_file": int(len(ph)), "n_samples": int(n), "n_loci": int(L), "probe_rows_read": int(n_rows),
          "probe_rows_unmapped": int(n_unmapped), "detection_p_threshold": DETP_MAX, "masked_fraction": n_masked / max(n_vals, 1),
          "nan_fraction_final": float(1 - fin.mean()), "beta_min": float(np.nanmin(out_beta)), "beta_max": float(np.nanmax(out_beta)),
          "age_min": float(sel.age.min()), "age_max": float(sel.age.max()), "n_male": int((sel.gender == "M").sum()), "n_female": int((sel.gender == "F").sum())}
    with h5py.File(out / "methylation.h5", "w") as h:
        h.create_dataset("beta", data=out_beta, chunks=(min(n, 128), 8192), compression="lzf")
        h.create_dataset("chrom", data=chrom, dtype=h5py.string_dtype())
        h.create_dataset("cpg_idx", data=cpg_idx)
        h.create_dataset("pos", data=posn)
        h.create_dataset("sample_name", data=sel["sample_name"].to_numpy(), dtype=h5py.string_dtype())
        for k, v in attrs.items():
            h.attrs[k] = v
        h.attrs["source_accession"] = "GSE55763"
    sel.drop(columns=["beta_col", "population_study"]).to_parquet(out / "phenotypes.parquet", index=False)
    cwm.to_parquet(out / "cpg_mapping.parquet", index=False)
    (out / "qc.json").write_text(json.dumps(qc, indent=2))
    print(json.dumps(qc, indent=2), flush=True)


if __name__ == "__main__":
    main()
