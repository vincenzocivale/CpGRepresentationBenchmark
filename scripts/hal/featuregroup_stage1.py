#!/usr/bin/env python3
"""Feature-group analysis of the measured-annotation arm (2,492 ENCODE tracks), stage 1 (inference-time ablation) and stage 2 helpers.
Written 2026-10-22. NOT RUN YET. Meant to be copied to <benchmark repo>/scripts/hal/ on the machine that runs it (dune) and executed there.

  define    catalog -> groups.json (+ counts tsv): assay, marks, mark classes, tissue family, biosample type, and SIZE-MATCHED RANDOM controls
  eval      stage 1: for each ablation, evaluate the FROZEN raw2492 best.pt on the VALIDATION view (mask 0.50) with the chosen track group
            permuted across loci (default) or zeroed, in a SHADOW run directory; nothing is written under the frozen run directories
  analyze   skill vs the per-CpG training mean overall / by variability decile / by CpG-island context, delta vs identity, vs random controls
  train     stage 2: train from scratch (120 epochs, identical config) with only (keep) or without (drop) a group; the group mask is applied to the
            locus representation, so architecture, budget and splits are identical to the frozen arm (see internal/FEATURE_GROUP_ANALYSIS_PLAN.md)
  configs   stage 2: write the training configs and a queue file for a list of ablations

Safety (stage 1): shadow dirs hold only symlinks to the frozen inputs (best.pt, prior_logit, locus/patient split); evaluation.patient_view is
forced to 'validation'; the sha256 of every frozen input is checked against configs/experiments/test_confirmation_v2/freeze_manifest.yaml
before and after; the 'identity' ablation must reproduce the frozen validation MSE@0.50 (stored in the manifest) to 1e-7 (observed 1.9e-9) before anything else runs.
Typical use (from the benchmark repo root, python of the benchmark env):
  python scripts/hal/featuregroup_stage1.py define --catalog <track_metadata_frozen.tsv> --out outputs/featuregroup_v1/groups.json --draws 3
  python scripts/hal/featuregroup_stage1.py eval --seed 17 --groups outputs/featuregroup_v1/groups.json --only identity     # smoke / reproducibility
  python scripts/hal/featuregroup_stage1.py eval --seed 17 --groups outputs/featuregroup_v1/groups.json                      # full seed
  python scripts/hal/featuregroup_stage1.py analyze --groups outputs/featuregroup_v1/groups.json --seeds 17 42 97 --out outputs/featuregroup_v1/stage1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml"
OUT_DEFAULT = ROOT / "outputs/featuregroup_v1"
N_TRACKS = 2492
ACTIVE = ["H3K4me3", "H3K27ac", "H3K4me1", "H3K9ac"]
TRANSCRIBED = ["H3K36me3"]
REPRESSIVE = ["H3K27me3", "H3K9me3"]
BIG_MARKS = ["DNase", "H3K4me3", "H3K36me3", "H3K27me3", "H3K4me1", "H3K9me3", "H3K27ac"]  # >= 200 tracks each
MIN_TERMS = 5          # coverage gate of the attribution campaign: >= 5 distinct biosample terms in a group
MASK = "0.50"


# ---------------------------------------------------------------------------------------------- groups
def _rng(name: str, extra: int = 0):
    return np.random.default_rng([20261022, zlib.crc32(name.encode()) & 0xFFFFFFFF, extra])


def cmd_define(a):
    cat = pd.read_csv(a.catalog, sep="\t")
    assert len(cat) == N_TRACKS and (cat.candidate_track_index.to_numpy() == np.arange(N_TRACKS)).all(), "catalog row i must be store column i"
    mark = cat["regulatory_mark"].fillna("NA").to_numpy()
    groups: dict[str, np.ndarray] = {}
    groups["assay:histone"] = np.flatnonzero(cat.assay.to_numpy() == "Histone ChIP-seq")
    groups["assay:dnase"] = np.flatnonzero(cat.assay.to_numpy() == "DNase-seq")
    for m in BIG_MARKS:
        groups[f"mark:{m}"] = np.flatnonzero(mark == m)
    histone_marks = sorted(set(mark[groups["assay:histone"]]))
    other = [m for m in histone_marks if m not in ACTIVE + TRANSCRIBED + REPRESSIVE]
    groups["class:active_promoter_enhancer"] = np.flatnonzero(np.isin(mark, ACTIVE))
    groups["class:transcribed"] = np.flatnonzero(np.isin(mark, TRANSCRIBED))
    groups["class:repressive"] = np.flatnonzero(np.isin(mark, REPRESSIVE))
    groups["class:other_histone"] = np.flatnonzero(np.isin(mark, other))
    for fam in sorted(cat.tissue_group.unique()):
        groups[f"tissue:{fam}"] = np.flatnonzero(cat.tissue_group.to_numpy() == fam)
    for bt in sorted(cat.biosample_type.dropna().unique()):
        groups[f"biotype:{bt.replace(' ', '_')}"] = np.flatnonzero(cat.biosample_type.to_numpy() == bt)

    rows, controls = [], {}
    for name, cols in groups.items():
        sub = cat.iloc[cols]
        rows.append({"group": name, "n_tracks": len(cols), "n_histone": int((sub.assay == "Histone ChIP-seq").sum()), "n_dnase": int((sub.assay == "DNase-seq").sum()),
                     "n_biosample_terms": int(sub.biosample_term_name.nunique()), "passes_coverage_gate": bool(sub.biosample_term_name.nunique() >= MIN_TERMS)})
        for d in range(a.draws):   # size-matched random tracks (uniform over all 2,492)
            controls[f"ctl:size:{name}:d{d}"] = {"of": name, "kind": "size", "cols": np.sort(_rng(name, d).choice(N_TRACKS, len(cols), replace=False))}
        if name.split(":")[0] in ("tissue", "biotype"):   # mark-composition-matched controls: same number of tracks per mark as the group
            per_mark = pd.Series(mark[cols]).value_counts()
            for d in range(a.draws):
                r = _rng(name, 1000 + d)
                pick = []
                for m, k in per_mark.items():
                    pool = np.flatnonzero(mark == m)
                    pick.append(r.choice(pool, min(k, len(pool)), replace=False))
                controls[f"ctl:markmatched:{name}:d{d}"] = {"of": name, "kind": "markmatched", "cols": np.sort(np.concatenate(pick))}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    excluded = [r["group"] for r in rows if not r["passes_coverage_gate"]]   # < 5 distinct biosample terms: not evaluated (coverage gate of the attribution campaign)
    out.write_text(json.dumps({"n_tracks": N_TRACKS, "catalog": str(a.catalog), "draws": a.draws, "excluded": excluded,
                               "groups": {k: v.tolist() for k, v in groups.items()},
                               "controls": {k: {"of": v["of"], "kind": v["kind"], "cols": v["cols"].tolist()} for k, v in controls.items()}}))
    pd.DataFrame(rows).to_csv(out.with_suffix(".counts.tsv"), sep="\t", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"{len(groups)} groups, {len(controls)} controls -> {out}")


def load_groups(path):
    g = json.loads(Path(path).read_text())
    ex = set(g.get("excluded", []))
    ab = {"identity": []}
    ab.update({k: v for k, v in g["groups"].items() if k not in ex})
    ab.update({k: v["cols"] for k, v in g["controls"].items() if v["of"] not in ex})
    return g, ab


# ---------------------------------------------------------------------------------------------- frozen inputs
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def frozen_run(seed: int) -> dict:
    man = yaml.safe_load(MANIFEST.read_text())
    return man["runs"][f"regulatory_raw2492__seed{seed}"]


def verify_frozen(seed: int) -> None:
    r = frozen_run(seed)
    for key, hk in (("best_pt", "best_sha256"), ("patient_split", "patient_split_sha256"), ("locus_split", "locus_split_sha256"),
                    ("prior_logit", "prior_logit_sha256"), ("resolved_config", "resolved_config_sha256")):
        got = sha256(ROOT / r[key])
        assert got == r[hk], f"frozen input changed or differs from the freeze: {key} seed {seed}"


# ---------------------------------------------------------------------------------------------- column mask hook
STATE = {"cols": None, "mode": "permute", "perm": None, "keep": None}


def install_hook():
    """Apply the group mask to every locus representation fetched from the store (observed and target alike). Idempotent."""
    from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore as S
    if getattr(S, "_fg_patched", False):
        return
    orig = S.get_by_matrix_columns

    def patched(self, matrix_columns):
        out = orig(self, matrix_columns)
        if STATE["keep"] is not None:        # stage 2 'keep': zero every track except the group
            out = np.array(out, copy=True)
            drop = np.setdiff1d(np.arange(out.shape[1]), STATE["keep"])
            out[:, drop] = 0
            return out
        c = STATE["cols"]
        if c is None or len(c) == 0:
            return out
        out = np.array(out, copy=True)
        if STATE["mode"] == "zero":
            out[:, c] = 0
        elif STATE["mode"] == "permute":   # the same permutation of loci for all tracks of the group: marginals and within-group correlation kept
            src = self._embedding_matrix[STATE["perm"][np.asarray(matrix_columns)]]
            out[:, c] = src[:, c]
        else:
            raise ValueError(STATE["mode"])
        return out

    S.get_by_matrix_columns = patched
    S._fg_patched = True


def locus_perm(n_loci: int) -> np.ndarray:
    return np.random.default_rng(20261022).permutation(n_loci)


# ---------------------------------------------------------------------------------------------- stage 1: eval
def eval_config(seed: int, out_root: Path) -> Path:
    r = frozen_run(seed)
    cfg = yaml.safe_load((ROOT / r["resolved_config"]).read_text())
    cfg["experiment"]["name"] = f"featuregroup_stage1__seed{seed}"
    cfg["experiment"]["output_root"] = str(out_root / "_unused")
    ev = cfg["evaluation"]
    ev.update(patient_view="validation", mask_fractions=[float(MASK)], selection_mask_fraction=float(MASK), save_predictions=True,
              preserve_run_files=True, allow_overwrite_split_dir=False, output_layout="split_dirs")
    for k in ("test_authorization", "test_freeze_manifest", "test_freeze_run_id"):
        ev.pop(k, None)
    ev["require_patient_view"] = "validation"
    assert ev["patient_view"] == "validation"
    p = out_root / "configs" / f"eval_seed{seed}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def make_shadow(seed: int, name: str, out_root: Path) -> Path:
    r = frozen_run(seed)
    frozen = (ROOT / r["run_dir"]).resolve()
    sh = (out_root / "shadow" / f"seed_{seed}" / name.replace(":", "__")).resolve()
    assert frozen not in sh.parents and sh != frozen, "shadow directory must live outside the frozen run directories"
    (sh / "checkpoints").mkdir(parents=True, exist_ok=True)
    for rel in ("locus_split.npz", "patient_split.npz", "prior_logit.npy"):
        link = sh / rel
        if not link.exists():
            link.symlink_to(frozen / rel)
    link = sh / "checkpoints" / "best.pt"
    if not link.exists():
        link.symlink_to(frozen / "checkpoints" / "best.pt")
    return sh


def frozen_val_mse(seed: int) -> float:
    return float(frozen_run(seed)["validation_mse_mask050"])


def cmd_eval(a):
    sys.path.insert(0, str(ROOT / "scripts"))
    import contextlib
    import io
    import run_masking_benchmark as rmb
    install_hook()
    g, ab = load_groups(a.groups)
    out_root = Path(a.out_root)
    names = [n for n in ab if (not a.only or any(o in n for o in a.only))]
    if "identity" in names:
        names = ["identity"] + [n for n in names if n != "identity"]
    verify_frozen(a.seed)
    cfg_path = eval_config(a.seed, out_root)
    STATE["mode"] = a.mode
    import h5py
    with h5py.File(ROOT / "data/methylation/tcga_array_official_full.h5") as h:
        STATE["perm"] = locus_perm(len(h["cpg_idx"]))
    for n in names:
        sh = make_shadow(a.seed, n, out_root)
        summ = sh / "evaluation/validation/summary.json"
        if summ.exists():
            continue
        STATE["cols"] = np.asarray(ab[n], dtype=np.int64)
        sys.argv = ["run_masking_benchmark.py", "--config", str(cfg_path), "--mode", "evaluate", "--run-dir", str(sh)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rmb.main()
        if n == "identity":     # reproducibility gate: the shadow evaluation must reproduce the frozen validation MSE@0.50
            s = json.loads(summ.read_text())
            mse = _find_mse(s)
            # tolerance 1e-7 (first run on hal: |diff| = 1.9e-9 at MSE 0.01356, i.e. float32/mixed-precision noise; smallest effect of interest is ~1e-4)
            print(f"identity check: MSE {mse:.12f} vs frozen {frozen_val_mse(a.seed):.12f} (|diff| {abs(mse - frozen_val_mse(a.seed)):.2e})", flush=True)
            assert abs(mse - frozen_val_mse(a.seed)) < 1e-7, f"identity does not reproduce the frozen validation MSE: {mse} vs {frozen_val_mse(a.seed)}"
            print(f"seed {a.seed}: identity reproduces frozen validation MSE@0.50 = {mse:.10f}", flush=True)
        print(f"done {n}", flush=True)
    verify_frozen(a.seed)
    print("frozen inputs unchanged (sha256 verified before and after)")


def _find_mse(o):
    if isinstance(o, dict):
        if f"mask_{MASK}" in o:
            return float(o[f"mask_{MASK}"]["mse"])
        for v in o.values():
            r = _find_mse(v)
            if r is not None:
                return r
    return None


# ---------------------------------------------------------------------------------------------- stage 1: analyze
def cmd_analyze(a):
    import h5py
    g, ab = load_groups(a.groups)
    out_root = Path(a.out_root)
    var = np.load(a.locus_var)["var"]
    vdec = np.searchsorted(np.quantile(var, np.linspace(0, 1, 11)[1:-1]), var)         # 0 = least variable
    with h5py.File(ROOT / "data/methylation/tcga_array_official_full.h5") as h:
        cpg = h["cpg_idx"][:]
    u = pd.read_parquet(a.covariates).set_index("cpg_idx").loc[cpg]
    ctx = u["context"].map({"island": 0, "shore": 1, "shelf": 2, "open_sea": 3}).to_numpy().astype(int)
    rows = []
    for seed in a.seeds:
        for n in ab:
            p = out_root / "shadow" / f"seed_{seed}" / n.replace(":", "__") / f"evaluation/validation/seen/mask_{MASK}/predictions.npz"
            if not p.exists():
                continue
            z = np.load(p)
            t, pr, pp, col = z["target"], z["prediction"], z["prior_prediction"], z["target_matrix_column"]
            ok = np.isfinite(t) & np.isfinite(pr) & np.isfinite(pp)
            t, pr, pp, col = t[ok], pr[ok], pp[ok], col[ok]
            se, sr, dobs, dpred = (pr - t) ** 2, (pp - t) ** 2, t - pp, pr - pp
            for stratum, lab, nlev in (("all", np.zeros(len(t), int), 1), ("var_decile", vdec[col], 10), ("context", ctx[col], 4)):
                for lv in range(nlev):
                    m = lab == lv
                    if m.sum() < 50:
                        continue
                    rows.append({"seed": seed, "ablation": n, "stratum": stratum, "level": lv + 1, "n": int(m.sum()), "mse": se[m].mean(),
                                 "skill": 1 - se[m].sum() / sr[m].sum(), "r_within": float(np.corrcoef(dobs[m], dpred[m])[0, 1])})
    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "stage1_long.csv", index=False)
    base = df[df.ablation == "identity"].set_index(["seed", "stratum", "level"]).skill
    df["delta_skill"] = [r.skill - base.get((r.seed, r.stratum, r.level), np.nan) for r in df.itertuples()]
    meta = {**{k: ("group", k, len(v)) for k, v in g["groups"].items()}, **{k: (v["kind"], v["of"], len(v["cols"])) for k, v in g["controls"].items()}}
    df["role"] = df.ablation.map(lambda x: meta.get(x, ("identity", x, 0))[0])
    df["of"] = df.ablation.map(lambda x: meta.get(x, ("identity", x, 0))[1])
    df["n_tracks"] = df.ablation.map(lambda x: meta.get(x, ("identity", x, 0))[2])
    agg = df.groupby(["role", "of", "ablation", "n_tracks", "stratum", "level"]).delta_skill.agg(["mean", "std", "count"]).reset_index()
    summ = []
    for r in agg[agg.role == "group"].itertuples():
        for kind in ("size", "markmatched"):
            c = agg[(agg.role == kind) & (agg.of == r.of) & (agg.stratum == r.stratum) & (agg.level == r.level)]
            if len(c):
                summ.append({"group": r.of, "n_tracks": r.n_tracks, "stratum": r.stratum, "level": r.level, "delta_skill": r.mean, "control": kind,
                             "control_mean": c["mean"].mean(), "control_min": c["mean"].min(), "control_max": c["mean"].max(), "n_controls": len(c),
                             "outside_control_range": bool(r.mean < c["mean"].min() or r.mean > c["mean"].max())})
    pd.DataFrame(summ).to_csv(out_root / "stage1_summary.csv", index=False)
    print(f"{len(df)} rows; summary -> {out_root / 'stage1_summary.csv'}")


# ---------------------------------------------------------------------------------------------- stage 2
def cmd_configs(a):
    g, ab = load_groups(a.groups)
    out_root = Path(a.out_root)
    lines = []
    for seed in a.seeds:
        r = frozen_run(seed)
        base = yaml.safe_load((ROOT / r["resolved_config"]).read_text())
        for spec in a.runs:                      # spec = <ablation>@<keep|drop>
            name, how = spec.rsplit("@", 1)
            assert name in ab and how in ("keep", "drop"), spec
            cfg = copy.deepcopy(base)
            tag = f"{name.replace(':', '-')}_{how}__seed{seed}"
            cfg["experiment"]["name"] = f"featuregroup_{tag}"
            cfg["experiment"]["output_root"] = str(out_root / "runs")
            cfg["evaluation"]["patient_view"] = "validation"
            cfg["evaluation"]["require_patient_view"] = "validation"
            for k in ("test_authorization", "test_freeze_manifest", "test_freeze_run_id", "preserve_run_files"):
                cfg["evaluation"].pop(k, None)
            p = out_root / "configs" / f"{tag}.yaml"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            lines.append(f"{tag} {p}")
    q = out_root / "stage2_queue.txt"
    q.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} training configs -> {out_root / 'configs'}; queue {q}")
    print("run each with: python scripts/hal/featuregroup_stage1.py train --config <cfg> --groups <groups.json> --ablation <name> --how <keep|drop>")


def cmd_train(a):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_masking_benchmark as rmb
    install_hook()
    g, ab = load_groups(a.groups)
    cols = np.asarray(ab[a.ablation], dtype=np.int64)
    if a.how == "keep":
        STATE["keep"] = cols
    else:
        STATE["cols"], STATE["mode"] = cols, "zero"        # 'drop' during training = the tracks are absent (zero input), same as the 'only' arms
    sys.argv = ["run_masking_benchmark.py", "--config", str(a.config), "--mode", "all"]
    rmb.main()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("define"); s.add_argument("--catalog", required=True); s.add_argument("--out", default=str(OUT_DEFAULT / "groups.json")); s.add_argument("--draws", type=int, default=3)
    s = sub.add_parser("eval"); s.add_argument("--seed", type=int, required=True); s.add_argument("--groups", required=True); s.add_argument("--out-root", default=str(OUT_DEFAULT / "stage1"))
    s.add_argument("--mode", choices=["permute", "zero"], default="permute"); s.add_argument("--only", nargs="*")
    s = sub.add_parser("analyze"); s.add_argument("--groups", required=True); s.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 97]); s.add_argument("--out-root", default=str(OUT_DEFAULT / "stage1"))
    s.add_argument("--locus-var", default=str(ROOT / "outputs/genomic_stratified/train_locus_var.npz")); s.add_argument("--covariates", default=str(ROOT / "data/derived/bioval_v2/covariates/universe_covariates.parquet"))
    s = sub.add_parser("configs"); s.add_argument("--groups", required=True); s.add_argument("--seeds", type=int, nargs="+", default=[17]); s.add_argument("--runs", nargs="+", required=True); s.add_argument("--out-root", default=str(OUT_DEFAULT / "stage2"))
    s = sub.add_parser("train"); s.add_argument("--config", required=True); s.add_argument("--groups", required=True); s.add_argument("--ablation", required=True); s.add_argument("--how", choices=["keep", "drop"], required=True)
    a = ap.parse_args()
    {"define": cmd_define, "eval": cmd_eval, "analyze": cmd_analyze, "configs": cmd_configs, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
