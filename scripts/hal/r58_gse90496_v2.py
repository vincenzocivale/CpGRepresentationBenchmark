#!/usr/bin/env python3
"""R58 item 4: GSE90496 (CNS tumours, 280 test samples) for the NTv3 2026 arms (ntv3_v2_pre, ntv3_v2_post), seed 17 only. Protocol of R39 (gse90496_regimes.py):
  A  frozen TCGA reader + TCGA per-CpG prior        B  frozen TCGA reader + CNS train prior          C  reader retrained on GSE90496 + CNS prior
Same dataset construction (context = target = CNS universe, panel 2,048, mask 0.50, mask seed 17001), same bootstrap code (gse90496_contrasts.Setting).
  configs     write the 2 CNS training configs (v1 ntv3_post config with the representation block swapped) + print the training command
  infer       regimes A and B for the frozen TCGA readers of the R55 freeze (configs/experiments/test_ntv3_v2_v1)         CPU or GPU, ~10 min / arm on CPU
  infer-c     regime C with the retrained readers (outputs/r58_gse90496_v1/benchmark/...)
  analyze     summary + paired contrasts (seed 17 for every arm, comparators from the 2025 outputs), C vs B
--split validation (default) writes <out>/<regime>_valcheck and reads no test sample; --split test reads the 280 GSE90496 TEST samples ONCE per regime and needs the
environment variable R58_TEST_OK="<who/when authorised>" (Vincenzo's ok) and refuses an existing output folder; C additionally refuses a run dir that has evaluation/test.
"""
from __future__ import annotations

import argparse, copy, hashlib, json, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/hal"))
import gse90496_contrasts as GC  # noqa: E402
import gse90496_regimes as G  # noqa: E402
import r58_ms  # noqa: E402  (R58_MS=1: regimes A/B at seeds 17/42/97 like the 2025 arms; regime C stays seed 17 as in 2025)

V2 = ["ntv3_v2_pre", "ntv3_v2_post"]
LABEL = {"ntv3_v2_pre": "NTv3-pre 2026", "ntv3_v2_post": "NTv3-post 2026", **GC.LABEL}
MAN = ROOT / "configs/experiments/test_ntv3_v2_v1/freeze_manifest.json"
OUT = "outputs/r58_gse90496_v1"
H5, PAT = G.H5, ROOT / "data/processed/GSE90496_external/patients_external_gse90496_v1.npz"
CFG_DIR = ROOT / "configs/experiments/r58_gse90496"
STORE = {"ntv3_v2_pre": "data/cache/representations/ntv3_v2_pre_latent_1mb.h5", "ntv3_v2_post": "data/cache/representations/ntv3_v2_post_latent_1mb.h5"}
V1 = ROOT / "outputs/paper_gse90496_regimes_v1"   # 2025 comparators (read only)
COMP = ["ntv3_pre_latent_native", "ntv3_post_latent_native", GC.CPGPT, GC.DEEP]
PAIRS = [(a, r) for a in V2 for r in (GC.CPGPT, GC.DEEP)] + [("ntv3_v2_post", "ntv3_v2_pre"), ("ntv3_v2_post", "ntv3_post_latent_native"), ("ntv3_v2_pre", "ntv3_pre_latent_native")]


def gate(split, out):
    if split != "test":
        return
    out = Path(out)
    ok = os.environ.get("R58_TEST_OK", "").strip()
    if not ok:
        sys.exit("TEST split of GSE90496 refused: set R58_TEST_OK='<who/when authorised>' only after Vincenzo's explicit ok")
    if out.exists():
        sys.exit(f"{out} exists: the test read is one-shot")
    print("test read authorised:", ok, flush=True)


def runs():
    return json.loads(MAN.read_text())["runs"]


def c_run(arm):
    d = sorted((ROOT / OUT / "benchmark/masking/external_gse90496_v1" / arm / "native_frozen/seed_17").glob("*/checkpoints/best.pt"))
    assert len(d) == 1, f"{arm}: expected one retrained run, got {d}"
    return d[0].parents[1]


def cmd_configs(a):
    tpl = yaml.safe_load((ROOT / "outputs/external_gse90496_v1/configs/ntv3_post_latent_native__seed17.yaml").read_text())
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for arm in V2:
        c = copy.deepcopy(tpl)
        c["experiment"].update(name=f"r58_gse90496_{arm}__seed17", output_root=f"{OUT}/benchmark")
        c["representation"].update(name=arm, store_h5=STORE[arm], source=f"{arm} (R55 store, 1,024-d, 1 Mb window)")
        c["representation"]["provenance"] = {"dim": 1024, "locus_fit_scope": "external_pretrained", "patient_specific": False, "role": "posthoc", "supervision": "see data/cache/representations json"}
        p = CFG_DIR / f"{arm}__seed17.yaml"; p.write_text(yaml.safe_dump(c, sort_keys=False)); print(p)
    print("train: PYTHONPATH=$PWD/src python scripts/run_masking_benchmark.py --config configs/experiments/r58_gse90496/<arm>__seed17.yaml --mode all   (validation view only, 120 epochs, GPU)")


def _ctx():
    import torch
    from torch.utils.data import DataLoader
    from cpg_repr_benchmark.data.masking import MaskFractionBatchSampler, MaskingDataset
    from cpg_repr_benchmark.evaluation.metrics import reconstruction_metrics
    from cpg_repr_benchmark.external import transfer as T
    from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore
    from cpg_repr_benchmark.training.engine import evaluate_loader
    return torch, DataLoader, MaskFractionBatchSampler, MaskingDataset, reconstruction_metrics, T, HDF5RepresentationStore, evaluate_loader


def _predict(model, store, prior, rows, columns, dev, ctx):
    torch, DataLoader, MFBS, MD, rm, T, _, evaluate_loader = ctx
    ds = MD(methylation_h5=H5, representation_store=store, prior_logit_full=prior, sample_indices=rows, context_columns=columns, target_columns=columns,
            panel_size=2048, mask_fractions=[0.5], seed=17001, beta_epsilon=1e-4)
    loader = DataLoader(ds, batch_sampler=MFBS(ds, 8, shuffle=False), num_workers=0)
    ds.set_epoch(0)
    _, ch = evaluate_loader(model, loader, dev)
    ch["panel_repeat"] = np.zeros(len(ch["sample_index"]), dtype=np.int64)
    return ch, rm(ch["prediction"], ch["target"], ch["prior_prediction"], target_matrix_column=ch["target_matrix_column"])


def _save(d, ch, m, split, regime, force=False):
    d.mkdir(parents=True, exist_ok=force or split != "test")
    np.savez(d / "predictions.npz", **ch)
    (d / "metrics.json").write_text(json.dumps({**m, "mask_fraction": 0.5, "mask_seed": 17001, "patient_view": split, "panel_repeats": 1, "regime": regime}, indent=1, default=float))


def cmd_infer(a):
    ctx = _ctx(); torch, T, Store = ctx[0], ctx[5], ctx[6]
    tag = "" if a.split == "test" else "_valcheck"
    seeds = a.seeds; V2R = r58_ms.v2_runs(ROOT, seeds)
    gate(a.split, ROOT / OUT / "regimeA" if seeds == [17] else ROOT / OUT / "regimeA" / V2[0] / f"seed_{seeds[0]}")   # one-shot per seed: a seed whose folder exists is refused
    with h5py.File(H5, "r") as g:
        gid = g["cpg_idx"][:].astype(np.int64)
    rows = np.asarray(np.load(PAT)[a.split]); assert len(rows) == 280
    cns = G.cns_run_dir(); columns = np.asarray(np.load(cns / "locus_split.npz")["train_matrix_columns"]); prior_cns = np.load(cns / "prior_logit.npy")
    v1_tcga = yaml.safe_load(G.TCGA_MANIFEST.read_text())["runs"]["regulatory_raw2492__seed17"]["run_dir"]
    cfg0 = yaml.safe_load((ROOT / v1_tcga / "resolved_config.yaml").read_text())
    prior_tcga = T.reindex_prior(np.load(ROOT / v1_tcga / "prior_logit.npy"), T.read_cpg_idx(ROOT / cfg0["dataset"]["methylation_h5"]), gid)
    dev = torch.device(a.device)
    for k, (arm, seed) in enumerate([(x, s) for x in V2 for s in seeds], 1):
        t0 = time.time(); rd = V2R[(arm, seed)]
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        assert np.allclose(np.load(rd / "prior_logit.npy"), np.load(ROOT / v1_tcga / "prior_logit.npy"), atol=1e-5), "TCGA prior of the 2026 reader differs from the 2025 one"
        store = Store(ROOT / cfg["representation"]["store_h5"], gid); assert store.coverage_mask[columns].all()
        model, _ = T.load_frozen_model(rd / "checkpoints/best.pt", store.dim, cfg.get("model")); model.to(dev)
        for regime, prior in (("A", prior_tcga), ("B", prior_cns)):
            ch, m = _predict(model, store, prior, rows, columns, dev, ctx)
            _save(ROOT / OUT / f"regime{regime}{tag}" / arm / f"seed_{seed}/mask_0.50", ch, m, a.split, regime)
            print(f"{arm} seed {seed} regime {regime} {a.split}: mse {m['mse']:.6f} prior {m['prior_mse']:.6f} mac {m['mac_pcc']:.4f}", flush=True)
        print(f"step {k}/{len(V2) * len(seeds)} {arm} seed {seed} {time.time() - t0:.0f}s", flush=True); store.close()


def cmd_infer_c(a):
    ctx = _ctx(); torch, T, Store = ctx[0], ctx[5], ctx[6]
    out = ROOT / OUT / ("regimeC" if a.split == "test" else "regimeC_valcheck"); gate(a.split, out)
    with h5py.File(H5, "r") as g:
        gid = g["cpg_idx"][:].astype(np.int64)
    rows = np.asarray(np.load(PAT)[a.split]); dev = torch.device(a.device)
    for k, arm in enumerate(V2, 1):
        t0 = time.time(); rd = c_run(arm)
        assert a.split != "test" or not (rd / "evaluation/test").exists(), f"{rd} already has a test evaluation"
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        columns = np.asarray(np.load(rd / "locus_split.npz")["train_matrix_columns"]); prior = np.load(rd / "prior_logit.npy")
        store = Store(ROOT / cfg["representation"]["store_h5"], gid); assert store.coverage_mask[columns].all()
        model, ep = T.load_frozen_model(rd / "checkpoints/best.pt", store.dim, cfg.get("model")); model.to(dev)
        ch, m = _predict(model, store, prior, rows, columns, dev, ctx)
        _save(out / arm / "seed_17/mask_0.50", ch, m, a.split, "C")
        msg = f"{arm} regime C {a.split}: mse {m['mse']:.6f} prior {m['prior_mse']:.6f} mac {m['mac_pcc']:.4f}"
        if a.split == "validation":  # reproduces the stored validation evaluation of the retrained run
            old = np.load(rd / "evaluation/validation/seen/mask_0.50/predictions.npz")
            assert np.array_equal(old["sample_index"], ch["sample_index"]) and np.array_equal(old["target_matrix_column"], ch["target_matrix_column"])
            msg += f" | stored max|dpred| {np.abs(old['prediction'] - ch['prediction']).max():.2e}"
        else:
            (out / arm / "freeze_note.json").write_text(json.dumps({"best_pt_sha256": hashlib.sha256((rd / "checkpoints/best.pt").read_bytes()).hexdigest(), "authorised": os.environ["R58_TEST_OK"]}))
        print(msg, flush=True); print(f"step {k}/{len(V2)} {arm} {time.time() - t0:.0f}s", flush=True); store.close()


def cmd_analyze_ms(a):
    """Regimes A/B with the 2026 readers at the seeds of the 2025 arms (per-seed rows + seed mean, same draw), 2025 comparators at the same seeds; C = seed 17 (2025 had one seed)."""
    SD = list(r58_ms.SEEDS)
    with h5py.File(H5, "r") as g:
        names = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in g["sample_name"][:]])
        registry = pd.DataFrame({"chr": [x.decode() if isinstance(x, bytes) else str(x) for x in g["chrom"][:]], "pos": g["pos"][:].astype(np.int64)})
    out = ROOT / a.out_dir; out.mkdir(parents=True, exist_ok=True); summ, ctr = [], []
    f = lambda base, r, arm, s: base / f"regime{r}" / arm / f"seed_{s}/mask_0.50/predictions.npz"  # noqa: E731
    for r in "ABC":
        sd = [17] if r == "C" else SD
        files = {(arm, s): f(ROOT / OUT, r, arm, s) for arm in V2 for s in sd}
        if r == "C" and not all(p.exists() for p in files.values()):
            print("regime C test files missing: skipped"); continue
        files |= {(arm, s): f(V1, r, arm, s) for arm in COMP for s in sd}
        S = GC.Setting(f"regime{r}", files, registry, names, a.replicates, a.seed, "test")
        assert S.P == 280 and S.n_entries == 286720
        for arm in V2 + COMP:
            pts = np.array([S.mse((arm, s))[0] for s in sd]); bs = np.mean([S.mse((arm, s))[1] for s in sd], 0); p = pts.mean()
            for s, q in zip(sd, pts):
                assert abs(q - S.metrics[(arm, s)]["mse"]) < 2e-6, (arm, s, q)
            summ.append({"regime": r, "arm": arm, "label": LABEL[arm], "n_seeds": len(sd), "mse": p, "mse_ci_lo": np.quantile(bs, .025), "mse_ci_hi": np.quantile(bs, .975), "mse_seed_sd": pts.std(ddof=1) if len(sd) > 1 else np.nan,
                         "prior_mse": S.prior_point, "skill": 1 - p / S.prior_point, "skill_ci_lo": np.quantile(1 - bs / S.prior_boot, .025), "skill_ci_hi": np.quantile(1 - bs / S.prior_boot, .975),
                         "mac_pcc": float(np.mean([S.metrics[(arm, s)]["mac_pcc"] for s in sd]))})
        for x, y in PAIRS:
            e = {s: (S.mse((x, s))[0] - S.mse((y, s))[0], S.mse((y, s))[0], S.mse((x, s))[1] - S.mse((y, s))[1], S.mse((y, s))[1]) for s in sd}
            tags = [(str(s), e[s]) for s in sd] + ([("mean", tuple(np.mean([e[s][i] for s in sd], 0) for i in range(4)))] if len(sd) > 1 else [])
            for tag, (d, base, de, be) in tags:
                ci, pv = GC.ci_p(d, de); rci, _ = GC.ci_p(d / base, de / be)
                ctr.append({"regime": r, "arm": x, "reference": y, "seed": tag, "delta_mse": d, "rel_delta_mse": d / base, "rel_ci_lo": rci[0], "rel_ci_hi": rci[1], "p_boot": pv})
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False); pd.DataFrame(ctr).to_csv(out / "contrasts.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(summ).round(5).to_string(index=False)); print(pd.DataFrame(ctr).round(4).to_string(index=False))


def cmd_analyze(a):
    if r58_ms.MS:
        return cmd_analyze_ms(a)
    with h5py.File(H5, "r") as g:
        names = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in g["sample_name"][:]])
        registry = pd.DataFrame({"chr": [x.decode() if isinstance(x, bytes) else str(x) for x in g["chrom"][:]], "pos": g["pos"][:].astype(np.int64)})
    out = ROOT / a.out_dir; out.mkdir(parents=True, exist_ok=True); summ, ctr = [], []
    f = lambda base, r, arm: base / f"regime{r}" / arm / "seed_17/mask_0.50/predictions.npz"  # noqa: E731
    for r in "ABC":
        files = {(arm, 17): f(ROOT / OUT, r, arm) for arm in V2}
        if r == "C" and not all(p.exists() for p in files.values()):
            print("regime C test files missing: skipped"); continue
        files |= {(arm, 17): f(V1, r, arm) for arm in COMP}
        S = GC.Setting(f"regime{r}", files, registry, names, a.replicates, a.seed, "test")
        assert S.P == 280 and S.n_entries == 286720
        for arm in V2 + COMP:
            p, b = S.mse((arm, 17)); m = S.metrics[(arm, 17)]
            assert abs(p - m["mse"]) < 2e-6, (arm, p, m["mse"])
            summ.append({"regime": r, "arm": arm, "label": LABEL[arm], "mse": p, "mse_ci_lo": np.quantile(b, .025), "mse_ci_hi": np.quantile(b, .975), "prior_mse": S.prior_point,
                         "skill": 1 - p / S.prior_point, "skill_ci_lo": np.quantile(1 - b / S.prior_boot, .025), "skill_ci_hi": np.quantile(1 - b / S.prior_boot, .975), "mac_pcc": m["mac_pcc"]})
        for x, y in PAIRS:
            (pa, ba), (pr, br) = S.mse((x, 17)), S.mse((y, 17)); d, de = pa - pr, ba - br
            ci, pv = GC.ci_p(d, de); rci, _ = GC.ci_p(d / pr, de / br)
            ctr.append({"regime": r, "arm": x, "reference": y, "delta_mse": d, "rel_delta_mse": d / pr, "rel_ci_lo": rci[0], "rel_ci_hi": rci[1], "p_boot": pv})
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False); pd.DataFrame(ctr).to_csv(out / "contrasts.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(summ).round(5).to_string(index=False)); print(pd.DataFrame(ctr).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("configs").set_defaults(fn=cmd_configs)
    for n, f in (("infer", cmd_infer), ("infer-c", cmd_infer_c), ("analyze", cmd_analyze)):
        p = sub.add_parser(n); p.add_argument("--device", default="cuda"); p.add_argument("--split", default="validation", choices=["validation", "test"])
        p.add_argument("--seeds", nargs="*", type=int, default=[17], help="infer only: training seeds of the frozen TCGA readers (42/97 need R58_MS=1)")
        p.add_argument("--replicates", type=int, default=2000); p.add_argument("--seed", type=int, default=17); p.add_argument("--out-dir", default=f"{OUT}/analysis_ms" if r58_ms.MS else f"{OUT}/analysis"); p.set_defaults(fn=f)
    a = ap.parse_args(); a.fn(a)
