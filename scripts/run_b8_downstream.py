"""B8 downstream-utility analysis (APPLIED/SUPPLEMENTARY): epigenetic clock (T1) and age-EWAS recovery (T2) on imputed
GSE40279 profiles, using the frozen in-cohort best.pt of each arm (inference only, VALIDATION subjects only).

Protocol: docs/B8_DOWNSTREAM_PROTOCOL.md (sha256 checked against outputs/b8_downstream/PROTOCOL_SHA256.txt).
Stages: `infer` (GPU/CPU, writes per-run predictions) and `analyze` (CPU, writes CSVs). Never reads the `test` split key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "b8_downstream"
PROTOCOL = REPO / "docs" / "B8_DOWNSTREAM_PROTOCOL.md"
MASK_FRACTIONS = (0.5, 0.7, 0.9)
SCENARIOS = ("S2", "S1")  # S2 primary (clock-site dropout), S1 clock sites fully unobserved
N_REP = 20
N_REP_T2 = 5
T2_MAX_LOCI = 2000
EWAS_DIR = REPO / "data/derived/ewas_v3"
BOOT_T2_AMENDED = 500
PANEL = 2048
MASK_SEED = 17001
PANEL_ARMS = ("cpgpt_large_locus", "deepcpg_dna_locus", "alphagenome_locus", "enformer_latent_native")
REFERENCE_ARMS = ("regulatory_histone_dnase", "functional_annotations_pca")
SEEDS = (17, 42, 97)
ROOTS = ("external_reconstruction_v1", "external_reconstruction_posthoc_foundation", "external_reconstruction_posthoc_alphagenome")
BOOT_T1, BOOT_SEED = 5000, 17


# ----------------------------------------------------------------------------- pure helpers (unit-tested)
def n_obs_for(m: float) -> int:
    return PANEL - round(PANEL * m)


def make_context(rng: np.random.Generator, n_universe: int, k_cols: np.ndarray, m: float, scenario: str):
    """Return (context_columns [n_obs], k_observed [|K|] bool). S2: round((1-m)|K|) clock sites observed + random fill outside K."""
    n_obs = n_obs_for(m)
    k_obs = np.zeros(len(k_cols), bool)
    if scenario == "S2":
        n_k = min(round((1.0 - m) * len(k_cols)), n_obs)
        k_obs[rng.choice(len(k_cols), size=n_k, replace=False)] = True
    elif scenario != "S1":
        raise ValueError(scenario)
    fixed = k_cols[k_obs]
    n_fill = n_obs - len(fixed)
    excl = np.zeros(n_universe, bool)
    excl[k_cols] = True
    pool = np.flatnonzero(~excl)
    fill = pool[rng.choice(len(pool), size=n_fill, replace=False)]
    return np.concatenate([fixed, fill]).astype(np.int64), k_obs


def mask_rng(row: int, m: float, rep: int, scenario: str) -> np.random.Generator:
    return np.random.default_rng([MASK_SEED, int(row), round(m * 1000), int(rep), SCENARIOS.index(scenario)])


def horvath_antitrafo(x: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    x = np.asarray(x, float)
    return np.where(x < 0, (1 + adult_age) * np.exp(np.minimum(x, 50)) - 1, (1 + adult_age) * x + adult_age)


def fit_affine(raw: np.ndarray, age: np.ndarray) -> tuple[float, float]:
    b, a = np.polyfit(raw, age, 1)
    return float(a), float(b)


def completed_profile(true: np.ndarray, pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    return np.where(obs, true, pred)


def pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson r along the last axis of x [..., n] vs y [n] (or broadcastable)."""
    xc = x - x.mean(-1, keepdims=True)
    yc = y - y.mean(-1, keepdims=True)
    den = np.sqrt((xc**2).sum(-1) * (yc**2).sum(-1))
    return (xc * yc).sum(-1) / np.where(den > 0, den, np.nan)


def boot_ci(stat_fn, n: int, reps: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = float(stat_fn(np.arange(n)))
    vals = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(reps)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


# ----------------------------------------------------------------------------- data
def protocol_check(write: bool = False) -> str:
    h = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    f = OUT / "PROTOCOL_SHA256.txt"
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        f.write_text(h + "\n")
    elif not f.exists() or f.read_text().split()[0] != h:
        sys.exit("protocol sha256 mismatch or missing: refusing to run (pre-registration violated)")
    return h


def discover_runs() -> list[dict]:
    runs = []
    for arm in PANEL_ARMS + REFERENCE_ARMS:
        for seed in SEEDS:
            cands = []
            for root in ROOTS:
                cands += sorted((REPO / "outputs" / root / "benchmark/masking/external_gse40279_v1" / arm / "native_frozen" / f"seed_{seed}").glob("*"))
            ok = [c for c in cands if (c / "history.json").exists() and (c / "checkpoints/best.pt").exists()]
            if not ok:
                print(f"[skip] {arm} seed {seed}: no complete run (history.json absent)")
                continue
            hist = json.loads((ok[-1] / "history.json").read_text())
            if len(hist) < 120:
                print(f"[skip] {arm} seed {seed}: only {len(hist)} epochs")
                continue
            runs.append({"arm": arm, "seed": seed, "dir": ok[-1], "role": "panel" if arm in PANEL_ARMS else "reference"})
    return runs


def load_clocks(source_cpg_idx: np.ndarray):
    import pandas as pd
    lookup = {int(v): i for i, v in enumerate(source_cpg_idx)}
    ann = REPO / "data/bio_annotations"
    out = {}
    for name in ("hannum", "horvath"):
        d = pd.read_parquet(ann / f"{name}_clock_coefficients.parquet")
        cols = np.array([lookup.get(int(c), -1) for c in d.cpg_idx])
        keep = cols >= 0
        out[name] = (cols[keep].astype(np.int64), d.coefficient.to_numpy(float)[keep], len(d))
    return out


def build_k(clocks):
    k_union = np.unique(np.concatenate([clocks["hannum"][0], clocks["horvath"][0]]))
    pos = {int(c): i for i, c in enumerate(k_union)}
    idx = {n: np.array([pos[int(c)] for c in clocks[n][0]]) for n in clocks}
    return k_union, idx


def load_cohort():
    import h5py
    import pandas as pd
    h5 = REPO / "data/derived/external_gse40279_v1/methylation.h5"
    with h5py.File(h5, "r") as f:
        cpg_ids = f["cpg_idx"][:].astype(np.int64)
        src = f["source_cpg_idx"][:].astype(np.int64)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_name"][:]]
    ph = pd.read_parquet(REPO / "data/processed/GSE40279/phenotypes.parquet")
    age_by_name = dict(zip(ph.sample_name, ph.age.astype(float)))
    age = np.array([age_by_name[n] for n in names])
    return h5, cpg_ids, src, age


def read_rows(h5: Path, rows: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
    """Read whole beta rows (optionally restricted to `cols`) in the order of `rows`."""
    import h5py
    rows = np.asarray(rows)
    out = []
    with h5py.File(h5, "r") as f:
        ds = f["beta"]
        for r in rows:
            v = np.asarray(ds[int(r), :], np.float32)
            out.append(v if cols is None else v[cols])
    return np.stack(out)


# ----------------------------------------------------------------------------- infer
def infer(args):
    import torch
    import yaml

    from cpg_repr_benchmark.models.model import MaskedMethylomeReconstructor
    from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore
    from cpg_repr_benchmark.training.priors import beta_to_logit

    protocol_check()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(exist_ok=True)
    h5, cpg_ids, src, age = load_cohort()
    clocks = load_clocks(src)
    k_cols, _ = build_k(clocks)
    runs = discover_runs()
    if args.only:
        runs = [r for r in runs if r["arm"] in args.only]
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(args.threads)
    val_rows = None
    prior0 = None
    ctx_cache: dict = {}
    manifest = {"runs": [], "protocol_sha256": protocol_check(), "k_size": len(k_cols)}
    for run in runs:
        d = run["dir"]
        ps = np.load(d / "patient_split.npz")
        train, val = ps["train"], ps["validation"]  # the 'test' key is deliberately never accessed
        if val_rows is None:
            val_rows = val
            vbeta = read_rows(h5, val)
            tbeta_k = read_rows(h5, train, k_cols)
            prior0 = None
            np.savez(OUT / "cohort_k.npz", k_cols=k_cols, val_rows=val, train_rows=train, val_age=age[val], train_age=age[train],
                     val_k=vbeta[:, k_cols], train_k=tbeta_k)
        elif not np.array_equal(val_rows, val):
            raise RuntimeError("validation rows differ across runs")
        cfg = yaml.safe_load((d / "resolved_config.yaml").read_text())
        rc = cfg["representation"]
        store_path = Path(rc["store_h5"])
        store = HDF5RepresentationStore(store_path if store_path.is_absolute() else REPO / store_path, cpg_ids,
                                        id_key=rc.get("id_key", "auto"), embedding_key=rc.get("embedding_key", "auto"))
        mc = cfg["model"]
        model = MaskedMethylomeReconstructor(store.dim, int(mc.get("locus_latent_dim", 256)), int(mc.get("token_dim", 256)),
                                             int(mc.get("patient_dim", 256)), int(mc.get("hidden_dim", 512)))
        state = torch.load(d / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.to(device).eval()
        prior = np.load(d / "prior_logit.npy")
        if prior0 is None:
            prior0 = prior
        elif not np.allclose(prior0, prior, atol=1e-6):
            raise RuntimeError("prior differs across runs; prior-fill baseline would not be arm-independent")
        eps = float(cfg["training"].get("beta_epsilon", 1e-4))
        n_u = len(cpg_ids)
        tgt_emb = torch.from_numpy(np.asarray(store.get_by_matrix_columns(k_cols), np.float32)).to(device)
        tgt_prior = torch.from_numpy(prior[k_cols].astype(np.float32)).to(device)
        pred = np.zeros((len(SCENARIOS), len(MASK_FRACTIONS), N_REP, len(val), len(k_cols)), np.float32)
        masks = np.zeros((len(SCENARIOS), len(MASK_FRACTIONS), N_REP, len(val), len(k_cols)), bool)
        with torch.no_grad():
            for si, sc in enumerate(SCENARIOS):
                for mi, m in enumerate(MASK_FRACTIONS):
                    for rep in range(N_REP):
                        key = (si, mi, rep)
                        if key not in ctx_cache:  # contexts are arm-independent (paired design)
                            pairs_ = [make_context(mask_rng(row, m, rep, sc), n_u, k_cols, m, sc) for row in val]
                            ctx_cache[key] = (np.stack([c for c, _ in pairs_]), np.stack([k for _, k in pairs_]))
                        ctx, kobs = ctx_cache[key]
                        masks[si, mi, rep] = kobs
                        beta_ctx = np.take_along_axis(vbeta, ctx, axis=1)
                        resid = beta_to_logit(beta_ctx, eps) - prior[ctx]
                        loc = torch.from_numpy(np.asarray(store.get_by_matrix_columns(ctx.reshape(-1)), np.float32)).reshape(len(val), ctx.shape[1], -1)
                        patient = model.encode_patient(loc.to(device), torch.from_numpy(resid.astype(np.float32)).to(device),
                                                       torch.ones(ctx.shape, dtype=torch.bool, device=device))
                        p = model.decode_targets(patient, tgt_emb.unsqueeze(0).expand(len(val), -1, -1),
                                                 tgt_prior.unsqueeze(0).expand(len(val), -1))
                        pred[si, mi, rep] = p.cpu().numpy()
        np.savez_compressed(OUT / "preds" / f"{run['arm']}__seed{run['seed']}.npz", pred=pred)
        if not (OUT / "masks.npz").exists():
            np.savez_compressed(OUT / "masks.npz", obs=masks)
        else:
            assert np.array_equal(np.load(OUT / "masks.npz")["obs"], masks), "mask mismatch across runs"
        sha = hashlib.sha256((d / "checkpoints/best.pt").read_bytes()).hexdigest()
        manifest["runs"].append({"arm": run["arm"], "seed": run["seed"], "role": run["role"], "dir": str(d.relative_to(REPO)),
                                 "best_pt_sha256": sha, "best_epoch": int(state.get("epoch", -1))})
        np.save(OUT / "prior_k.npy", prior[k_cols])
        print("done", run["arm"], run["seed"], flush=True)
        del store, model
    mf = OUT / "infer_manifest.json"
    if mf.exists():  # merge with earlier invocations (e.g. an arm that finished training later)
        old = {(r["arm"], r["seed"]): r for r in json.loads(mf.read_text())["runs"]}
        old.update({(r["arm"], r["seed"]): r for r in manifest["runs"]})
        manifest["runs"] = list(old.values())
    mf.write_text(json.dumps(manifest, indent=2))


# ----------------------------------------------------------------------------- analyze
def clock_predictors(coh, clocks, k_idx):
    """Return dict clock -> function(profile [..., |K|]) -> age, fitted only on TRAIN subjects."""
    tk, tage = coh["train_k"].astype(float), coh["train_age"]
    fns = {}
    hn = clocks["hannum"][1]
    raw_h = lambda x: x[..., k_idx["hannum"]] @ hn
    a, b = fit_affine(raw_h(tk), tage)
    fns["C1_hannum"] = lambda x: a + b * raw_h(x)
    hv = clocks["horvath"][1]
    raw_v = lambda x: horvath_antitrafo(0.695507258 + x[..., k_idx["horvath"]] @ hv)
    a2, b2 = fit_affine(raw_v(tk), tage)
    fns["C2_horvath"] = lambda x: a2 + b2 * raw_v(x)
    from sklearn.linear_model import RidgeCV
    sel = np.union1d(k_idx["hannum"], k_idx["horvath"])
    rid = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5).fit(tk[:, sel], tage)
    fns["C3_ridge"] = lambda x: rid.predict(x[..., sel].reshape(-1, len(sel))).reshape(x.shape[:-1])
    return fns, {"C1": [a, b], "C2": [a2, b2], "C3_alpha": float(rid.alpha_)}


def analyze(args):
    protocol_check()
    import pandas as pd
    coh = np.load(OUT / "cohort_k.npz")
    obs_all = np.load(OUT / "masks.npz")["obs"]
    prior_beta = 1 / (1 + np.exp(-np.load(OUT / "prior_k.npy").astype(float)))
    _, _, src, _ = load_cohort()
    clocks = load_clocks(src)
    k_cols, k_idx = build_k(clocks)
    assert np.array_equal(k_cols, coh["k_cols"])
    fns, calib = clock_predictors(coh, clocks, k_idx)
    vk, vage = coh["val_k"].astype(float), coh["val_age"]
    n = len(vage)
    infer_manifest = json.loads((OUT / "infer_manifest.json").read_text())
    arms = sorted({r["arm"] for r in infer_manifest["runs"]}, key=lambda a: (a in REFERENCE_ARMS, a))
    role = {r["arm"]: r["role"] for r in infer_manifest["runs"]}
    role["prior_fill"], role["oracle"] = "baseline", "upper_bound"
    preds = {a: np.stack([np.load(OUT / "preds" / f"{a}__seed{r['seed']}.npz")["pred"] for r in infer_manifest["runs"] if r["arm"] == a]) for a in arms}

    t1_rows, t1_con = [], []

    for cname, fn in fns.items():
        oracle_age = fn(vk)
        for si, sc in enumerate(SCENARIOS):
            for mi, m in enumerate(MASK_FRACTIONS):
                obs = obs_all[si, mi]  # [rep, subj, K]
                prof = {"prior_fill": np.where(obs, vk[None], prior_beta[None, None])[None]}  # [1(seed), rep, subj, K]
                for a in arms:
                    prof[a] = completed_profile(vk[None, None], preds[a][:, si, mi], obs[None])
                ages = {a: fn(p) for a, p in prof.items()}  # [seed, rep, subj]
                ages["oracle"] = np.broadcast_to(oracle_age, (1, 1, n))
                # per-subject error (mean over seeds and repeats); MAE bootstrap = resample subjects
                err = {a_: np.abs(P - vage).mean(axis=(0, 1)) for a_, P in ages.items()}
                for a, P in ages.items():
                    mp, ml, mh = boot_ci(lambda idx, e=err[a]: e[idx].mean(), n, BOOT_T1, BOOT_SEED)
                    rp, rl, rh = boot_ci(lambda idx, P=P: np.nanmean(pearson_rows(P[..., idx], vage[idx])), n, BOOT_T1 // 5, BOOT_SEED)
                    per_seed = [float(np.abs(P[s] - vage).mean()) for s in range(P.shape[0])]
                    t1_rows.append({"clock": cname, "scenario": sc, "mask": m, "arm": a, "role": role.get(a, ""), "n_seeds": P.shape[0],
                                    "mae": mp, "mae_lo": ml, "mae_hi": mh, "r": rp, "r_lo": rl, "r_hi": rh,
                                    "mae_per_seed": json.dumps(per_seed)})
                pairs = [(a, "prior_fill") for a in arms] + [(a, "oracle") for a in arms]
                if m == 0.7:
                    pairs += [(a, b) for a in ("alphagenome_locus", "enformer_latent_native") for b in ("cpgpt_large_locus", "deepcpg_dna_locus")]
                for a, b in pairs:
                    if a not in err or b not in err:
                        continue
                    d_i = err[b] - err[a]  # positive: arm a has lower error than comparator b
                    dp, dl, dh = boot_ci(lambda idx, d_i=d_i: d_i[idx].mean(), n, BOOT_T1, BOOT_SEED)
                    t1_con.append({"clock": cname, "scenario": sc, "mask": m, "arm": a, "comparator": b, "delta_mae_comp_minus_arm": dp,
                                   "lo": dl, "hi": dh, "ci_excludes_0": bool(dl > 0 or dh < 0)})
    pd.DataFrame(t1_rows).to_csv(OUT / "summary_t1_clock.csv", index=False)
    pd.DataFrame(t1_con).to_csv(OUT / "contrasts_t1_clock.csv", index=False)
    (OUT / "analysis_meta.json").write_text(json.dumps({"calibration": calib, "n_val": n, "arms": arms, "n_rep": N_REP,
                                                        "k_size": len(k_cols), "hannum_covered": len(clocks["hannum"][0]),
                                                        "horvath_covered": len(clocks["horvath"][0]),
                                                        "protocol_sha256": protocol_check()}, indent=2))
    print("analysis written to", OUT)


# ----------------------------------------------------------------------------- T2 (EWAS-v3 sets), AMENDMENT 1
def ewas_sets(source_cpg_idx: np.ndarray, k_cols: np.ndarray):
    """13 frozen primary sets, covered loci, <=T2_MAX_LOCI sampled with default_rng(17) per task (sorted task order)."""
    lookup = {int(v): i for i, v in enumerate(source_cpg_idx)}
    names = sorted(p.name[: -len("_primary.npy")] for p in EWAS_DIR.glob("*_primary.npy"))
    sets = {}
    for nm in names:
        ids = np.load(EWAS_DIR / f"{nm}_primary.npy")
        cols = np.unique([lookup[int(c)] for c in ids if int(c) in lookup])
        cols = np.setdiff1d(cols, k_cols)
        rng = np.random.default_rng(BOOT_SEED)
        if len(cols) > T2_MAX_LOCI:
            cols = np.sort(rng.choice(cols, T2_MAX_LOCI, replace=False))
        sets[nm] = cols
    return sets


def infer_t2(args):
    import torch
    import yaml

    from cpg_repr_benchmark.models.model import MaskedMethylomeReconstructor
    from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore
    from cpg_repr_benchmark.training.priors import beta_to_logit

    protocol_check()
    (OUT / "preds_t2").mkdir(parents=True, exist_ok=True)
    h5, cpg_ids, src, age = load_cohort()
    k_cols, _ = build_k(load_clocks(src))
    sets = ewas_sets(src, k_cols)
    e_all = np.unique(np.concatenate(list(sets.values())))
    excl = np.zeros(len(cpg_ids), bool)
    excl[e_all] = True
    excl[k_cols] = True
    pool = np.flatnonzero(~excl)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(args.threads)
    val = None
    vbeta = None
    ctx_cache: dict = {}
    for run in discover_runs():
        if args.only and run["arm"] not in args.only:
            continue
        d = run["dir"]
        ps = np.load(d / "patient_split.npz")
        if val is None:
            val = ps["validation"]  # 'test' never accessed
            vbeta = read_rows(h5, val)
            np.savez(OUT / "cohort_e.npz", e_all=e_all, val_e=vbeta[:, e_all], val_age=age[val],
                     **{f"set__{k}": np.searchsorted(e_all, v) for k, v in sets.items()})
        cfg = yaml.safe_load((d / "resolved_config.yaml").read_text())
        rc = cfg["representation"]
        sp = Path(rc["store_h5"])
        store = HDF5RepresentationStore(sp if sp.is_absolute() else REPO / sp, cpg_ids, id_key=rc.get("id_key", "auto"),
                                        embedding_key=rc.get("embedding_key", "auto"))
        mc = cfg["model"]
        model = MaskedMethylomeReconstructor(store.dim, int(mc.get("locus_latent_dim", 256)), int(mc.get("token_dim", 256)),
                                             int(mc.get("patient_dim", 256)), int(mc.get("hidden_dim", 512)))
        model.load_state_dict(torch.load(d / "checkpoints/best.pt", map_location="cpu", weights_only=False)["model"])
        model.to(device).eval()
        prior = np.load(d / "prior_logit.npy")
        eps = float(cfg["training"].get("beta_epsilon", 1e-4))
        e_emb = torch.from_numpy(np.asarray(store.get_by_matrix_columns(e_all), np.float32))
        e_prior = torch.from_numpy(prior[e_all].astype(np.float32))
        out = np.zeros((len(MASK_FRACTIONS), N_REP_T2, len(val), len(e_all)), np.float16)
        with torch.no_grad():
            for mi, m in enumerate(MASK_FRACTIONS):
                for rep in range(N_REP_T2):
                    key = (mi, rep)
                    if key not in ctx_cache:
                        ctx_cache[key] = np.stack([pool[np.random.default_rng([MASK_SEED, int(r), round(m * 1000), rep, 2]).choice(
                            len(pool), n_obs_for(m), replace=False)] for r in val])
                    ctx = ctx_cache[key]
                    resid = beta_to_logit(np.take_along_axis(vbeta, ctx, axis=1), eps) - prior[ctx]
                    loc = torch.from_numpy(np.asarray(store.get_by_matrix_columns(ctx.reshape(-1)), np.float32)).reshape(len(val), ctx.shape[1], -1)
                    patient = model.encode_patient(loc.to(device), torch.from_numpy(resid.astype(np.float32)).to(device),
                                                   torch.ones(ctx.shape, dtype=torch.bool, device=device))
                    for s in range(0, len(e_all), 2048):
                        te = e_emb[s:s + 2048].to(device).unsqueeze(0).expand(len(val), -1, -1)
                        tp = e_prior[s:s + 2048].to(device).unsqueeze(0).expand(len(val), -1)
                        out[mi, rep, :, s:s + 2048] = model.decode_targets(patient, te, tp).cpu().numpy().astype(np.float16)
        np.savez(OUT / "preds_t2" / f"{run['arm']}__seed{run['seed']}.npz", pred=out)
        print("t2 done", run["arm"], run["seed"], flush=True)
        del store, model


_T2: dict = {}


def _t2_job(job):
    a, mi = job
    X = _T2["preds"][a][:, mi]
    per_task = {}
    for tk, loc in _T2["task_idx"].items():
        pts = [np.nanmean(v) for v in _T2["stats"](X, np.arange(_T2["n"]), loc)]
        bs = np.array([[np.nanmean(v) for v in _T2["stats"](X, idx, loc)] for idx in _T2["draws"]])
        per_task[tk] = (pts, bs)
    return per_task


def analyze_t2(args):
    import pandas as pd
    protocol_check()
    coh = np.load(OUT / "cohort_e.npz")
    V = coh["val_e"].astype(np.float32)
    age = coh["val_age"]
    n = len(age)
    task_idx = {k[5:]: coh[k] for k in coh.files if k.startswith("set__")}
    manifest = json.loads((OUT / "infer_manifest.json").read_text())
    arms = sorted({r["arm"] for r in manifest["runs"] if (OUT / "preds_t2" / f"{r['arm']}__seed{r['seed']}.npz").exists()},
                  key=lambda a: (a in REFERENCE_ARMS, a))
    role = {r["arm"]: r["role"] for r in manifest["runs"]}
    preds = {a: np.stack([np.load(OUT / "preds_t2" / f"{a}__seed{r['seed']}.npz")["pred"].astype(np.float32)
                          for r in manifest["runs"] if r["arm"] == a]) for a in arms}  # [seed, m, rep, subj, E]

    def stats(X, idx_subj, loc):  # X [..., subj, E]
        Xs = X[..., idx_subj, :][..., loc]
        Vs = V[idx_subj][:, loc]
        ag = age[idx_subj]
        r_loc = pearson_rows(np.swapaxes(Xs, -1, -2), np.swapaxes(Vs, -1, -2))  # [..., E]
        a_x = pearson_rows(np.swapaxes(Xs, -1, -2), ag)
        a_v = pearson_rows(Vs.T, ag)
        return np.nanmean(r_loc, axis=(-1)), pearson_rows(a_x, a_v)  # each [...]

    rng = np.random.default_rng(BOOT_SEED)
    draws = [rng.integers(0, n, n) for _ in range(BOOT_T2_AMENDED)]
    rows, cons = [], []
    _T2.update(stats=stats, preds=preds, task_idx=task_idx, n=n, draws=draws)

    import multiprocessing as mp
    jobs = [(a, mi) for mi in range(len(MASK_FRACTIONS)) for a in arms]
    with mp.get_context("fork").Pool(min(args.threads, len(jobs))) as pool:
        results = dict(zip(jobs, pool.map(_t2_job, jobs, chunksize=1)))
    for mi, m in enumerate(MASK_FRACTIONS):
        res = {a: results[(a, mi)] for a in arms}
        for a in arms:
            for ei, ename in enumerate(("locus_fidelity_r", "age_association_retained")):
                for tk, (pts, bs) in res[a].items():
                    lo, hi = np.nanpercentile(bs[:, ei], [2.5, 97.5])
                    rows.append({"task": tk, "mask": m, "arm": a, "role": role[a], "endpoint": ename, "value": pts[ei], "lo": lo, "hi": hi})
                pooled_p = np.nanmean([res[a][tk][0][ei] for tk in task_idx])
                pooled_b = np.nanmean([res[a][tk][1][:, ei] for tk in task_idx], axis=0)
                lo, hi = np.nanpercentile(pooled_b, [2.5, 97.5])
                rows.append({"task": "POOLED_13", "mask": m, "arm": a, "role": role[a], "endpoint": ename, "value": pooled_p, "lo": lo, "hi": hi})
        # prior-fill and oracle rows (constants by definition)
        for ename in ("locus_fidelity_r", "age_association_retained"):
            rows.append({"task": "POOLED_13", "mask": m, "arm": "prior_fill", "role": "baseline", "endpoint": ename, "value": 0.0, "lo": 0.0, "hi": 0.0})
            rows.append({"task": "POOLED_13", "mask": m, "arm": "oracle", "role": "upper_bound", "endpoint": ename, "value": 1.0, "lo": 1.0, "hi": 1.0})
        if m == 0.7:
            for a in ("alphagenome_locus", "enformer_latent_native"):
                for b in ("cpgpt_large_locus", "deepcpg_dna_locus"):
                    if a in res and b in res:
                        for ei, ename in enumerate(("locus_fidelity_r", "age_association_retained")):
                            pa = np.nanmean([res[a][tk][1][:, ei] for tk in task_idx], axis=0)
                            pb = np.nanmean([res[b][tk][1][:, ei] for tk in task_idx], axis=0)
                            dp = np.nanmean([res[a][tk][0][ei] - res[b][tk][0][ei] for tk in task_idx])
                            lo, hi = np.nanpercentile(pa - pb, [2.5, 97.5])
                            cons.append({"mask": m, "arm": a, "comparator": b, "endpoint": ename, "delta_arm_minus_comp": dp, "lo": lo, "hi": hi,
                                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    pd.DataFrame(rows).to_csv(OUT / "summary_t2_ewas_v3.csv", index=False)
    pd.DataFrame(cons).to_csv(OUT / "contrasts_t2_ewas_v3.csv", index=False)
    print("t2 analysis written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("hash", "infer", "analyze", "infer_t2", "analyze_t2"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    sys.path.insert(0, str(REPO / "src"))
    if args.stage == "hash":
        print(protocol_check(write=True))
    elif args.stage == "infer":
        infer(args)
    elif args.stage == "analyze":
        analyze(args)
    elif args.stage == "infer_t2":
        infer_t2(args)
    else:
        analyze_t2(args)


if __name__ == "__main__":
    main()
