#!/usr/bin/env python3
"""R39: how much local calibration GSE90496 needs. Regimes A and B (inference only; C is a separate, frozen step).

  A  frozen TCGA reader + TCGA prior (per-CpG train-patient mean of the TCGA runs, re-indexed to the GSE90496 columns by cpg_idx)
  B  frozen TCGA reader + CNS prior (the existing zero-shot of external_zeroshot_test.py; re-run here as a self-check)

`infer`   re-runs inference for the 24 frozen TCGA checkpoints at mask 0.50 on the 280 GSE90496 TEST samples, same dataset construction as
          transfer.evaluate_model (panel 2048, mask seed 17001, context = target = CNS universe), once per prior.  CPU or GPU.
          Writes <out>/regime{A,B}/<arm>/seed_<s>/mask_0.50/{predictions.npz,metrics.json}.  B must equal the stored zero-shot predictions.
`analyze` MSE, skills against both priors, within-CpG r, paired bootstrap contrasts (code of gse90496_contrasts.py), A vs B.

  python scripts/hal/gse90496_regimes.py infer --out-dir outputs/paper_gse90496_regimes_v1 --device cuda
  python scripts/hal/gse90496_regimes.py analyze --out-dir outputs/paper_gse90496_regimes_v1
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/hal"))
import gse90496_contrasts as GC  # noqa: E402

EXT = ROOT / GC.EXT
ZS = EXT / "zeroshot_test"
TCGA_MANIFEST = ROOT / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml"
SEEDS, ARMS = GC.SEEDS, GC.ARMS
H5 = ROOT / "data/processed/GSE90496_external/methylation.h5"


def cns_run_dir():
    return sorted((EXT / "benchmark/masking/external_gse90496_v1/regulatory_raw2492/native_frozen/seed_17").glob("*/prior_logit.npy"))[-1].parent


def infer(a):
    import torch
    from torch.utils.data import DataLoader
    from cpg_repr_benchmark.data.masking import MaskFractionBatchSampler, MaskingDataset
    from cpg_repr_benchmark.evaluation.metrics import reconstruction_metrics
    from cpg_repr_benchmark.external import transfer as T
    from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore
    from cpg_repr_benchmark.training.engine import evaluate_loader
    out = ROOT / a.out_dir
    tcga = yaml.safe_load(TCGA_MANIFEST.read_text())["runs"]
    cns = cns_run_dir()
    prior_cns = np.load(cns / "prior_logit.npy")
    with h5py.File(H5, "r") as g:
        gid = g["cpg_idx"][:].astype(np.int64)
    rows = np.asarray(np.load(ROOT / "data/processed/GSE90496_external/patients_external_gse90496_v1.npz")["test"])
    columns = np.asarray(np.load(cns / "locus_split.npz")["train_matrix_columns"])
    assert len(rows) == 280 and len(columns) == len(prior_cns) == len(gid)
    # TCGA prior: identical in all 24 runs (checked by sha256), re-indexed on global cpg_idx
    rd0 = ROOT / tcga["regulatory_raw2492__seed17"]["run_dir"]
    cfg0 = yaml.safe_load((rd0 / "resolved_config.yaml").read_text())
    tid = T.read_cpg_idx(ROOT / cfg0["dataset"]["methylation_h5"])
    prior_tcga = T.reindex_prior(np.load(rd0 / "prior_logit.npy"), tid, gid)   # raises if a CNS locus is missing in TCGA
    print("TCGA prior covers", len(prior_tcga), "of", len(gid), "GSE90496 loci", flush=True)
    priors = {"A": prior_tcga, "B": prior_cns}
    dev = torch.device(a.device)
    for arm in ARMS:
        ecfg = yaml.safe_load((ZS / arm / "seed_17/eval_test.yaml").read_text())
        store = HDF5RepresentationStore(ROOT / ecfg["representation"]["store_h5"], gid)
        assert store.coverage_mask[columns].all()
        for seed in SEEDS:
            t0 = time.time()
            rid = f"{arm}__seed{seed}"
            model, _ = T.load_frozen_model(ZS / arm / f"seed_{seed}/shadow/checkpoints/best.pt", store.dim, ecfg.get("model"))
            model.to(dev)
            for regime, prior in priors.items():
                d = out / f"regime{regime}" / arm / f"seed_{seed}" / "mask_0.50"
                if (d / "metrics.json").exists():
                    continue
                ds = MaskingDataset(methylation_h5=H5, representation_store=store, prior_logit_full=prior, sample_indices=rows,
                                    context_columns=columns, target_columns=columns, panel_size=2048, mask_fractions=[0.5], seed=17001, beta_epsilon=1e-4)
                loader = DataLoader(ds, batch_sampler=MaskFractionBatchSampler(ds, 8, shuffle=False), num_workers=0)
                ds.set_epoch(0)
                _, ch = evaluate_loader(model, loader, dev)
                ch["panel_repeat"] = np.zeros(len(ch["sample_index"]), dtype=np.int64)
                m = reconstruction_metrics(ch["prediction"], ch["target"], ch["prior_prediction"], target_matrix_column=ch["target_matrix_column"])
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / "predictions.npz", **ch)
                (d / "metrics.json").write_text(json.dumps({**m, "mask_fraction": 0.5, "mask_seed": 17001, "patient_view": "test", "panel_repeats": 1,
                                                            "regime": regime}, indent=1, default=float))
                print(f"{rid} regime {regime}: mse {m['mse']:.6f} prior {m['prior_mse']:.6f}", flush=True)
            del model
            print(f"step {ARMS.index(arm) * 3 + SEEDS.index(seed) + 1}/24 {rid} {time.time() - t0:.0f}s", flush=True)
        store.close()


def wcpg_r(z, mean):
    """Within-CpG r: corr over entries of (prediction - mean_j) with (target - mean_j); mean = per-CpG prior given as probability."""
    ok = np.isfinite(z["target"]) & np.isfinite(z["prediction"])
    return float(np.corrcoef((z["prediction"] - mean)[ok], (z["target"] - mean)[ok])[0, 1])


def analyze(a):
    out = ROOT / a.out_dir
    with h5py.File(H5, "r") as g:
        names = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in g["sample_name"][:]])
        registry = pd.DataFrame({"chr": [x.decode() if isinstance(x, bytes) else str(x) for x in g["chrom"][:]], "pos": g["pos"][:].astype(np.int64)})
    files = {r: {(arm, s): out / f"regime{r}" / arm / f"seed_{s}/mask_0.50/predictions.npz" for arm in ARMS for s in SEEDS} for r in "AB"}
    stored = {(arm, s): ZS / arm / f"seed_{s}/shadow/evaluation/test/seen/mask_0.50/predictions.npz" for arm in ARMS for s in SEEDS}
    # --- self-check: regime B re-inference equals the stored zero-shot predictions
    chk = []
    for k, f in stored.items():
        old, new = np.load(f), np.load(files["B"][k])
        assert np.array_equal(old["sample_index"], new["sample_index"]) and np.array_equal(old["target_matrix_column"], new["target_matrix_column"])
        chk.append({"arm": k[0], "seed": k[1], "max_abs_pred_diff": float(np.abs(old["prediction"] - new["prediction"]).max()),
                    "mse_stored": float(np.mean((old["prediction"] - old["target"]) ** 2)), "mse_rerun": float(np.mean((new["prediction"] - new["target"]) ** 2))})
    chk = pd.DataFrame(chk); chk.to_csv(out / "self_check_regimeB.csv", index=False)
    print("self-check B vs stored: max |pred diff| =", chk.max_abs_pred_diff.max(), " max |mse diff| =", (chk.mse_stored - chk.mse_rerun).abs().max(), flush=True)
    prior_cns = np.load(files["B"][(ARMS[0], 17)])["prior_prediction"]
    prior_tcga = np.load(files["A"][(ARMS[0], 17)])["prior_prediction"]
    S = {r: GC.Setting(f"regime{r}", files[r], registry, names, a.replicates, a.seed, "test") for r in "AB"}
    for r in "AB":
        assert S[r].P == 280 and S[r].n_entries == 286720, (r, S[r].P, S[r].n_entries)
    # priors alone on the masked entries (common targets)
    tgt = np.load(files["B"][(ARMS[0], 17)])["target"]
    mse_pc, mse_pt = float(np.mean((prior_cns - tgt) ** 2)), float(np.mean((prior_tcga - tgt) ** 2))
    ok = np.isfinite(tgt); assert ok.all()
    rows, summ = [], []
    for r in "AB":
        s = S[r]
        # the Setting reference prior is the regime's own prior (prior_prediction of its files)
        sm = GC.summary_rows(s, SEEDS, None, f"regime{r}")
        for row in sm.itertuples():
            zs = [np.load(files[r][(row.arm, sd)]) for sd in SEEDS]
            pm = np.mean([z["prediction"] for z in zs], 0)
            mse_s = np.mean([np.mean((z["prediction"] - z["target"]) ** 2) for z in zs])
            rr = {k: np.mean([wcpg_r(z, p) for z in zs]) for k, p in (("r_vs_cns_mean", prior_cns), ("r_vs_tcga_mean", prior_tcga))}
            summ.append({"regime": r, "arm": row.arm, "label": GC.LABEL[row.arm], "mse": row.mse, "mse_ci_lo": row.mse_ci_lo, "mse_ci_hi": row.mse_ci_hi,
                         "mse_seed_sd": row.mse_seed_sd, "skill_vs_cns_prior": 1 - mse_s / mse_pc, "skill_vs_tcga_prior": 1 - mse_s / mse_pt,
                         "skill_own_prior": row.skill, "skill_own_ci_lo": row.skill_ci_lo, "skill_own_ci_hi": row.skill_ci_hi, **rr,
                         "r_own_prior": rr["r_vs_cns_mean"] if r == "B" else rr["r_vs_tcga_mean"]})
        c = GC.contrast_rows(s, SEEDS, None, f"regime{r}"); c.insert(0, "regime", r); rows.append(c)
    summ = pd.DataFrame(summ); summ.to_csv(out / "summary_regimes.csv", index=False)
    C = pd.concat(rows); C.to_csv(out / "contrasts_regimes.csv", index=False)
    priors = {"mse_cns_prior": mse_pc, "mse_tcga_prior": mse_pt, "n_entries": int(tgt.size),
              "r_tcga_vs_cns_prior_prob": float(np.corrcoef(prior_cns.ravel(), prior_tcga.ravel())[0, 1])}
    (out / "priors_alone.json").write_text(json.dumps(priors, indent=1))
    pd.set_option("display.width", 250)
    print(priors); print(summ.round(5).to_string(index=False))
    print(C[C.seed == "mean"][["regime", "family", "arm", "reference", "rel_delta_mse", "rel_delta_mse_ci_lo", "rel_delta_mse_ci_hi", "p_boot"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("infer", infer), ("analyze", analyze)):
        p = sub.add_parser(n); p.add_argument("--out-dir", required=True); p.add_argument("--device", default="cuda")
        p.add_argument("--replicates", type=int, default=2000); p.add_argument("--seed", type=int, default=17); p.set_defaults(fn=f)
    a = ap.parse_args(); a.fn(a)
