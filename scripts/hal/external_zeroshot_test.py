#!/usr/bin/env python3
"""Zero-shot external validation on the GSE90496 TEST split (primary analysis of Amendment 1, docs/EXTERNAL_GSE90496_PROTOCOL.md).

The 24 frozen TCGA checkpoints (8 representations x seeds 17/42/97) are evaluated ONCE on the 280 GSE90496 test samples, with the
per-CpG prior computed on the GSE90496 training samples. Nothing is retrained and no frozen run directory is written: each evaluation
uses a shadow run directory of symlinks. Run from the benchmark repo root on hal.

  freeze   build the 24 evaluation configs, shadow dirs and the sha256 freeze manifest (final, authorised); refuses to overwrite
  run      evaluate every frozen config once (skips those already evaluated; the engine refuses a second write into a split dir)
  analyze  metrics per run and seed mean, the 11 pre-specified contrasts (crossed sample x 1-Mb block bootstrap, 2,000 replicates),
           replication rule, skill by variability decile and by material; writes outputs/external_gse90496_v1/zeroshot_test/analysis/
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cpg_repr_benchmark.external import zeroshot_gate as zg  # noqa: E402

TCGA_MANIFEST = ROOT / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml"
EXT = ROOT / "outputs/external_gse90496_v1"
ZS = EXT / "zeroshot_test"
PRIOR_RUN_ARM = "regulatory_raw2492"
ARMS = ["enformer_latent_native", "sei_latent_native", "alphagenome_locus", "ntv3_post_latent_native", "regulatory_raw2492",
        "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native"]
SEEDS = [17, 42, 97]
S2F = ARMS[:4]
SEQ = ["cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native"]
CONTRASTS = ([("P1", a, b) for a in ("alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native")
              for b in ("cpgpt_large_locus", "deepcpg_dna_locus")]
             + [("P2", "ntv3_post_latent_native", "ntv3_pre_latent_native")]
             + [("P3", "regulatory_raw2492", b) for b in ("cpgpt_large_locus", "deepcpg_dna_locus")])
CODE_FILES = ["scripts/hal/external_zeroshot_test.py", "src/cpg_repr_benchmark/external/zeroshot_gate.py",
              "src/cpg_repr_benchmark/experiments/eval_layout.py", "scripts/run_masking_benchmark.py",
              "src/cpg_repr_benchmark/training/engine.py", "src/cpg_repr_benchmark/encode_atlas/statistics.py",
              "docs/EXTERNAL_GSE90496_PROTOCOL.md"]


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT.resolve())) if Path(p).resolve().is_relative_to(ROOT.resolve()) else str(p)


def prior_run_dir() -> Path:
    hits = sorted((EXT / "benchmark/masking/external_gse90496_v1" / PRIOR_RUN_ARM).glob("*/seed_17/*/prior_logit.npy"))
    if not hits:
        raise SystemExit("no external run with a prior yet")
    return hits[-1].parent


def run_id(arm, seed):
    return f"{arm}__seed{seed}"


def cmd_freeze(a):
    man_path = ROOT / zg.MANIFEST_REL
    if man_path.exists():
        raise SystemExit(f"{man_path} exists; refusing to overwrite")
    tcga = yaml.safe_load(TCGA_MANIFEST.read_text())["runs"]
    ext = prior_run_dir()
    ecfg = yaml.safe_load((ext / "resolved_config.yaml").read_text())
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            rid = run_id(arm, seed)
            t = tcga[rid]
            base = ZS / arm / f"seed_{seed}"
            sh = base / "shadow"
            (sh / "checkpoints").mkdir(parents=True, exist_ok=False)
            links = {"locus_split.npz": ext / "locus_split.npz", "patient_split.npz": ext / "patient_split.npz",
                     "prior_logit.npy": ext / "prior_logit.npy", "checkpoints/best.pt": ROOT / t["best_pt"]}
            for r, src in links.items():
                (sh / r).symlink_to(Path(src).resolve())
            cfg = yaml.safe_load((ROOT / t["resolved_config"]).read_text())
            cfg["dataset"] = ecfg["dataset"]
            cfg["experiment"]["locus_split"] = ecfg["experiment"]["locus_split"]
            cfg["experiment"]["name"] = f"zeroshot_gse90496_{rid}"
            cfg["experiment"]["output_root"] = rel(base / "_unused")
            ev = cfg["evaluation"]
            for k in ("test_freeze_manifest", "require_patient_view"):   # the engine guard allows require_patient_view only for validation
                ev.pop(k, None)
            ev.update(patient_view="test", save_predictions=True, preserve_run_files=True,
                      allow_overwrite_split_dir=False, output_layout="split_dirs", test_authorization=zg.POLICY, test_freeze_run_id=rid)
            cp = base / "eval_test.yaml"
            cp.write_text(yaml.safe_dump(cfg, sort_keys=False))
            cfg_loaded = yaml.safe_load(cp.read_text())
            files = {rel(sh / "checkpoints/best.pt"): zg.sha256_file(sh / "checkpoints/best.pt"), rel(cp): zg.sha256_file(cp)}
            assert files[rel(sh / "checkpoints/best.pt")] == t["best_sha256"], f"{rid}: best.pt differs from the TCGA freeze"
            runs[rid] = {"arm": arm, "seed": seed, "shadow_dir": rel(sh), "eval_config": rel(cp), "tcga_best_pt": t["best_pt"],
                         "eval_config_canonical_sha256": zg.canonical_cfg_sha256(cfg_loaded), "files": files}
            print("frozen", rid, flush=True)
    ds = ecfg["dataset"]
    shared = [ds["methylation_h5"], ds["patient_protocol"], ecfg["experiment"]["locus_split"]["protocol_path"],
              rel(ext / "prior_logit.npy"), rel(ext / "patient_split.npz"), rel(ext / "locus_split.npz")] + CODE_FILES
    m = {"policy": zg.POLICY, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "freeze_state": "final", "test_set_authorized": True,
         "authorization": "user decision 2026-10-23 (Amendment 1 of docs/EXTERNAL_GSE90496_PROTOCOL.md); one evaluation per checkpoint",
         "prior_source_run": rel(ext), "shared_files": {p: zg.sha256_file(ROOT / p) for p in shared}, "runs": runs}
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(m, indent=1))
    print(f"wrote {rel(man_path)} with {len(runs)} runs; final, authorised")


def find_metrics(d, frac):
    if isinstance(d, dict):
        if frac in d and isinstance(d[frac], dict) and "mse" in d[frac]:
            return d[frac]
        for v in d.values():
            r = find_metrics(v, frac)
            if r:
                return r
    return None


def cmd_run(a):
    import run_masking_benchmark as rmb
    m = json.loads((ROOT / zg.MANIFEST_REL).read_text())
    for rid, e in m["runs"].items():
        if a.only and e["arm"] not in a.only:
            continue
        sh = ROOT / e["shadow_dir"]
        summ = sh / "evaluation/test/summary.json"
        if summ.exists():
            print("skip (already evaluated)", rid, flush=True)
            continue
        print(datetime.now().strftime("%T"), "EVAL", rid, flush=True)
        sys.argv = ["run_masking_benchmark.py", "--config", str(ROOT / e["eval_config"]), "--mode", "evaluate", "--run-dir", str(sh)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rmb.main()
        r = find_metrics(json.loads(summ.read_text()), "mask_0.50")
        print(f"  {rid}: mse {r['mse']:.6f} prior {r['prior_mse']:.6f} skill {r['skill_vs_prior']:+.4f}", flush=True)


def load_pred(e):
    z = np.load(ROOT / e["shadow_dir"] / "evaluation/test/seen/mask_0.50/predictions.npz")
    return {k: z[k] for k in ("prediction", "target", "prior_prediction", "target_matrix_column", "sample_index")}


def cmd_analyze(a):
    import h5py
    import pandas as pd
    from cpg_repr_benchmark.encode_atlas.statistics import paired_bootstrap, prediction_table
    m = json.loads((ROOT / zg.MANIFEST_REL).read_text())
    out = ZS / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    ds = yaml.safe_load((ROOT / m["runs"]["regulatory_raw2492__seed17"]["eval_config"]).read_text())["dataset"]
    with h5py.File(ROOT / ds["methylation_h5"]) as h:
        dec = lambda v: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v])  # noqa: E731
        registry = pd.DataFrame({"chr": dec(h["chrom"][:]), "pos": np.asarray(h["pos"][:])})
        names = list(dec(h["sample_name"][:]))
    P = {(e["arm"], e["seed"]): load_pred(e) for e in m["runs"].values()}
    ref = P[("regulatory_raw2492", 17)]
    for k, z in P.items():   # all evaluations must share samples, cells and targets
        assert np.array_equal(z["sample_index"], ref["sample_index"]) and np.array_equal(z["target_matrix_column"], ref["target_matrix_column"]), k
        assert np.allclose(z["target"], ref["target"], equal_nan=True), k
    for arm in ARMS:
        z = dict(P[(arm, 17)])
        z["prediction"] = np.mean([P[(arm, s)]["prediction"] for s in SEEDS], 0)
        P[(arm, "mean")] = z

    def metrics(z):
        t, p, pr = z["target"], z["prediction"], z["prior_prediction"]
        ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(pr)
        mse, ref_mse = np.mean((p - t)[ok] ** 2), np.mean((pr - t)[ok] ** 2)
        do, dp = (t - pr)[ok], (p - pr)[ok]
        return {"n": int(ok.sum()), "mse": float(mse), "mse_ref": float(ref_mse), "skill": float(1 - mse / ref_mse),
                "within_cpg_r": float(np.corrcoef(dp, do)[0, 1]), "slope": float(np.cov(dp, do)[0, 1] / np.var(dp, ddof=1))}
    rows = [{"arm": arm, "seed": str(s), **metrics(P[(arm, s)])} for arm in ARMS for s in SEEDS + ["mean"]]
    pd.DataFrame(rows).to_csv(out / "metrics_mask050_test.csv", index=False)

    tables = {k: prediction_table(z, registry, names) for k, z in P.items()}
    crows = []
    for fam, A, B in CONTRASTS:
        for s in SEEDS + ["mean"]:
            r = paired_bootstrap(tables[(B, s)], tables[(A, s)], seed=17, replicates=a.replicates)
            crows.append({"family": fam, "arm": A, "reference": B, "seed": str(s), "rel_delta_mse": r["relative_delta_mse"],
                          "rel_ci_lo": r["relative_ci95"][0], "rel_ci_hi": r["relative_ci95"][1], "delta_mse": r["delta_mse"],
                          "ci_lo": r["ci95"][0], "ci_hi": r["ci95"][1], "p": r["p"], "n_samples": r["n_patients"], "n_blocks": r["n_blocks"]})
            print(fam, A, "vs", B, s, f"{100 * r['relative_delta_mse']:+.1f}% [{100 * r['relative_ci95'][0]:+.1f}, {100 * r['relative_ci95'][1]:+.1f}]", flush=True)
    C = pd.DataFrame(crows)
    sm = C[C.seed == "mean"].copy()
    order = np.argsort(sm.p.to_numpy())
    adj, run = np.empty(len(sm)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(sm) - rank) * sm.p.to_numpy()[i]))
        adj[i] = run
    C.loc[sm.index, "p_holm"] = adj
    C.to_csv(out / "contrasts_test.csv", index=False)

    # replication rule (pre-specified): (a) >= 7/8 P1 contrasts with CI < 0 in all three seeds; (b) mean S2F skill > mean sequence-only skill per seed
    p1 = C[(C.family == "P1") & C.seed.isin([str(s) for s in SEEDS])]
    ok_contrasts = int(p1.groupby(["arm", "reference"]).rel_ci_hi.apply(lambda v: bool((v < 0).all())).sum())
    M = pd.DataFrame(rows)
    rule_b = {str(s): bool(M[(M.seed == str(s)) & M.arm.isin(S2F)].skill.mean() > M[(M.seed == str(s)) & M.arm.isin(SEQ)].skill.mean()) for s in SEEDS}
    verdict = "replicated" if ok_contrasts >= 7 and all(rule_b.values()) else ("partial" if ok_contrasts >= 4 else "not replicated")
    res = {"p1_contrasts_ci_below_zero_all_seeds": ok_contrasts, "p1_total": 8, "rule_b_per_seed": rule_b, "verdict": verdict}

    # descriptive: skill by train-variability decile and by material (seed-mean predictions)
    v = np.load(ROOT / "data/processed/GSE90496_external/train_locus_var.npz")["var"]
    dec_edges = np.quantile(v, np.linspace(0, 1, 11)[1:-1]); vdec = np.searchsorted(dec_edges, v)
    ph = pd.read_parquet(ROOT / "data/processed/GSE90496_external/phenotypes.parquet").set_index("row")
    drows = []
    for arm in ARMS:
        z = P[(arm, "mean")]
        t, p, pr, col = z["target"], z["prediction"], z["prior_prediction"], z["target_matrix_column"]
        mat = ph.loc[z["sample_index"], "material"].to_numpy()[:, None].repeat(t.shape[1], 1)
        ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(pr)
        for name, g in (("var_decile", vdec[col] + 1), ("material", mat)):
            for lvl in np.unique(g[ok]):
                s_ = ok & (g == lvl)
                drows.append({"arm": arm, "stratum": name, "level": str(lvl), "n": int(s_.sum()),
                              "skill": float(1 - np.mean((p - t)[s_] ** 2) / np.mean((pr - t)[s_] ** 2))})
    pd.DataFrame(drows).to_csv(out / "strata_test.csv", index=False)
    (out / "replication.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(pd.DataFrame(rows)[lambda d: d.seed == "mean"][["arm", "mse", "skill", "within_cpg_r", "slope"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    r = sub.add_parser("run"); r.add_argument("--only", nargs="*"); r.set_defaults(fn=cmd_run)
    an = sub.add_parser("analyze"); an.add_argument("--replicates", type=int, default=2000); an.set_defaults(fn=cmd_analyze)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
