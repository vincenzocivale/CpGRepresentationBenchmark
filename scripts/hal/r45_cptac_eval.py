#!/usr/bin/env python3
"""R45 (revision/2026-11-20-r45-protocol.md): frozen TCGA readers on CPTAC-3 EPIC, CpGs outside the 450K array. hal, CPU/GPU, no retraining.

Subcommands (all write under outputs/paper_r45_cptac_v1/):
  norm        protocol 4: CPTAC vs TCGA-training beta distributions on shared probes (TCGA train patients only).
  check-tcga  input path check: my tensor builder + decoder call reproduces the stored VALIDATION predictions of the frozen readers (no CPTAC, no TCGA test).
  accept      protocol 3: 5,000 control loci, stored vs re-extracted embeddings: mean-beta probe r and reader-prediction r on TCGA validation patients.
  probe       ridge probe embedding -> TCGA train mean logit(beta), fitted on all TCGA universe loci (never CPTAC), predicted for the new loci.
  infer       protocol 5-6: per arm x seed, observed panel (1,024 shared CpGs) + all new loci as targets, delta saved (prior applied in analyze).
  analyze     protocol 7: MSE, skills, within-CpG r, paired bootstrap contrasts (samples x 1-Mb blocks), per-tissue breakdown.
Reader: pred = sigmoid(prior_logit[target] + delta(patient, target embedding)); delta never sees the prior (25eb0b1), so priors are swapped at analysis time.
Reader consumption of the observed panel: embedding of each observed CpG + (logit(beta, eps 1e-4) - TCGA per-CpG prior logit) as residual, 1,024 tokens (panel 2048 x mask 0.5).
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
import gse90496_contrasts as GC  # noqa: E402  (weights, ci_p: same bootstrap as EXP-036)
from cpg_repr_benchmark.data.methylation import read_axis  # noqa: E402
from cpg_repr_benchmark.training.priors import beta_to_logit  # noqa: E402

OUT = ROOT / "outputs/paper_r45_cptac_v1"
D = ROOT / "data/derived"
TCGA_H5 = ROOT / "data/methylation/tcga_array_official_full.h5"
REGISTRY = ROOT / "data/cpg/registries/array_cpg_map.parquet"
MANIFEST = ROOT / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml"
MANIFEST_CAD = ROOT / "configs/experiments/test_caduceus_v1/freeze_manifest.json"  # R56: Caduceus readers were frozen in their own manifest
ARMS = ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "ntv3_pre_latent_native", "cpgpt_large_locus", "regulatory_raw2492", "sei_latent_native", "deepcpg_dna_locus", "caduceus_ph_locus"]  # sei_latent_native: R53b; deepcpg_dna_locus, caduceus_ph_locus: R56
LABEL = {"alphagenome_locus": "AlphaGenome", "enformer_latent_native": "Enformer", "ntv3_post_latent_native": "NTv3-post",
         "ntv3_pre_latent_native": "NTv3-pre", "cpgpt_large_locus": "CpGPT-large", "regulatory_raw2492": "ENCODE (measured chromatin)", "sei_latent_native": "Sei", "deepcpg_dna_locus": "DeepCpG", "caduceus_ph_locus": "Caduceus-Ph"}
NEW_H5 = {a: D / f"r45_emb/{a}.h5" for a in ARMS}
NEW_H5["alphagenome_locus"] = D / "r45_emb/alphagenome_locus.h5"; NEW_H5["cpgpt_large_locus"] = D / "r45_emb/cpgpt_locus_large.h5"
SEEDS = [17, 42, 97]
PAIRS_EXTRA = []  # R58 wrapper appends (arm, reference, label) contrasts
EPS, N_OBS, OBS_SEED, HALF_SEED = 1e-4, 1024, 17001, 17
HELDOUT_FOLD = 99
TISSUE = {"Bronchus and lung": "Lung", "Kidney": "Kidney", "Uterus, NOS": "Uterus", "Brain": "Brain", "Skin": "Skin", "Pancreas": "Pancreas"}
sig = lambda z: 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------ shared loaders
def runs():
    return {**yaml.safe_load(MANIFEST.read_text())["runs"], **json.loads(MANIFEST_CAD.read_text())["runs"]}


def run_dir(arm, seed):
    return ROOT / runs()[f"{arm}__seed{seed}"]["run_dir"]


def tcga_axis():
    gid, _ = read_axis(TCGA_H5)
    return gid


class StoreLite:
    """Same mapping as HDF5RepresentationStore (store rows -> methylation-matrix column order, fp16 kept) but one sequential read of /embedding
    (the h5py fancy-index read of 408k rows used by the original class takes tens of minutes on this disk). Full coverage is asserted."""
    def __init__(self, path, gid):
        with h5py.File(path, "r") as h:
            ids = h["cpg_idx"][:].astype(np.int64); emb = h["embedding"][:]
        o = np.argsort(ids); pos = np.searchsorted(ids[o], gid)
        assert (pos < len(ids)).all() and (ids[o][pos] == gid).all(), "store does not cover the TCGA universe"
        self._m = emb[o[pos]]; self.dim = emb.shape[1]
        self.coverage_mask = np.ones(len(gid), bool)

    def get_by_matrix_columns(self, cols):
        return self._m[np.asarray(cols, dtype=np.int64)]


def make_store(arm, gid):
    cfg = yaml.safe_load((run_dir(arm, 17) / "resolved_config.yaml").read_text())
    return StoreLite(ROOT / cfg["representation"]["store_h5"], gid), cfg


def new_embedding(arm, cpg_idx):
    """Embedding rows of the R45 registry for cpg_idx (float32). Regulatory arm: unpack the ENCODE peak bits (raw2492 columns)."""
    cpg_idx = np.asarray(cpg_idx, dtype=np.int64)
    if arm == "regulatory_raw2492":
        z = np.load(D / "r45_loci/r45_regulatory_peaks.npz")
        ids, bits = z["cpg_idx"], z["bits"]
        o = np.argsort(ids); pos = o[np.searchsorted(ids[o], cpg_idx)]; assert (ids[pos] == cpg_idx).all()
        return np.unpackbits(bits[pos], axis=1)[:, z["raw2492_cols"]].astype(np.float32)
    with h5py.File(NEW_H5[arm], "r") as h:
        ids = h["cpg_idx"][:].astype(np.int64)
        o = np.argsort(ids); pos = np.searchsorted(ids[o], cpg_idx)
        assert (pos < len(ids)).all() and (ids[o][pos] == cpg_idx).all(), f"{arm}: loci missing in the new embedding file"
        rows = o[pos]; srt = np.argsort(rows)
        e = h["embedding"][rows[srt]]
    out = np.empty_like(e); out[srt] = e
    return out.astype(np.float32)


def load_model(arm, seed, dim, dev):
    from cpg_repr_benchmark.external import transfer as T
    rd = run_dir(arm, seed)
    cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
    m, _ = T.load_frozen_model(rd / "checkpoints/best.pt", dim, cfg.get("model"))
    return m.to(dev)


def cols_of(gid, cpg_idx):
    o = np.argsort(gid); pos = np.searchsorted(gid[o], cpg_idx)
    assert (gid[o][np.minimum(pos, len(gid) - 1)] == cpg_idx).all()
    return o[pos]


def prior_of(arm, seed=17):
    return np.load(run_dir(arm, seed) / "prior_logit.npy")


def global_logit():
    e = json.loads((run_dir("regulatory_raw2492", 17) / "experiment.json").read_text())
    return float(beta_to_logit(np.array([e["global_train_beta_prior"]]), EPS)[0])


# ------------------------------------------------------------------ the reader input path (what is verified on TCGA validation)
import torch  # noqa: E402


def encode_patients(model, obs_emb, obs_beta, obs_prior):
    """obs_emb (B,K,D) float32, obs_beta (B,K), obs_prior (B,K) logit -> patient vectors (B,256)."""
    resid = (beta_to_logit(obs_beta, EPS) - obs_prior).astype(np.float32)
    dev = next(model.parameters()).device
    e = torch.from_numpy(obs_emb).to(dev); r = torch.from_numpy(resid).to(dev)
    return model.encode_patient(e, r, torch.ones(e.shape[:2], dtype=torch.bool, device=dev))


def decode_delta(model, patient, tgt_latent, chunk=16384):
    """patient (1,256), tgt_latent (n,256) = locus_adapter(target embedding) -> delta (n,) numpy (logit offset)."""
    out = [model.decoder(patient, tgt_latent[i:i + chunk][None])[0] for i in range(0, len(tgt_latent), chunk)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def deltas_for(model, store_emb_fn, obs_cols, obs_beta, prior, tgt_emb, batch=16):
    """Per sample b: observed (obs_cols[b], obs_beta[b]) from the TCGA stored embeddings, targets tgt_emb (n,D) shared by all samples."""
    dev = next(model.parameters()).device
    lat = model.locus_adapter(torch.from_numpy(tgt_emb).to(dev))
    res = np.empty((len(obs_cols), len(tgt_emb)), dtype=np.float32)
    for s in range(0, len(obs_cols), batch):
        c = obs_cols[s:s + batch]
        pat = encode_patients(model, store_emb_fn(c), obs_beta[s:s + batch], prior[c])
        for j in range(len(c)):
            res[s + j] = decode_delta(model, pat[j:j + 1], lat)
    return res


# ------------------------------------------------------------------ ridge probe
def probe_predict(store, gid, X_new, train_cols, exclude=None):
    """Ridge (alpha by inner leave-one-chromosome-fold-out CV, R10 code path) fitted on TCGA train loci `train_cols` (embedding of the stored
    store -> train-patient mean beta / logit), predicted for the rows of X_new. Returns (p_beta_logit, p_logit, alpha)."""
    import state_info_common as S
    from cpg_repr_benchmark.data.chromosomes import chromosome_by_cpg
    chrom = np.asarray(chromosome_by_cpg(gid, REGISTRY))
    prior = prior_of_cache["p"]
    tc = np.asarray(train_cols)
    X = np.concatenate([store.get_by_matrix_columns(tc).astype(np.float32), X_new.astype(np.float32)])
    fold = np.concatenate([S.M.folds_for(chrom[tc]), np.full(len(X_new), HELDOUT_FOLD)])
    y = prior[tc].astype(np.float64)
    Y = np.zeros((len(X), 2)); Y[:len(tc), 0] = sig(y); Y[:len(tc), 1] = y
    te, pred, alpha = S.ridge_fold(X, Y, fold, HELDOUT_FOLD)
    assert (te == np.arange(len(tc), len(X))).all()
    lo, hi = beta_to_logit(np.array([EPS]), EPS)[0], beta_to_logit(np.array([1 - EPS]), EPS)[0]
    return beta_to_logit(pred[:, 0], EPS), np.clip(pred[:, 1], lo, hi), alpha


prior_of_cache = {}


# ------------------------------------------------------------------ CPTAC data
def cptac():
    P = D / "r45_cptac"
    samples = pd.read_csv(P / "samples.tsv", sep="\t"); loci = pd.read_parquet(P / "loci.parquet")
    B = np.load(P / "beta_u16_sample_x_locus.npy", mmap_mode="r")
    assert B.shape == (len(samples), len(loci))
    ns = int((loci.role == "shared").sum()); assert (loci.role.iloc[:ns] == "shared").all()
    perm = np.random.default_rng(HALF_SEED).permutation(len(samples))
    half = len(samples) // 2
    prior_half, eval_half = np.sort(perm[:half]), np.sort(perm[half:])
    grp = samples.tissue.map(TISSUE).fillna("Head and neck").to_numpy()
    return samples, loci, B, ns, prior_half, eval_half, grp


def deq(u):
    u = np.asarray(u); return np.where(u == 65535, np.nan, u.astype(np.float32) / 65534)


# ------------------------------------------------------------------ norm
def cmd_norm(a):
    OUT.mkdir(parents=True, exist_ok=True)
    samples, loci, B, ns, ph, eh, grp = cptac()
    gid = tcga_axis()
    shared = loci.iloc[:ns]; tc = cols_of(gid, shared.cpg_idx.to_numpy())
    ps = np.load(run_dir("regulatory_raw2492", 17) / "patient_split.npz"); train = np.sort(ps["train"])
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    def per_sample(get, n, chunk):
        rows = []
        for i in range(0, n, chunk):
            m = get(i, min(n, i + chunk)); f = np.isfinite(m)
            rows.append(np.column_stack([np.nanmean(m, 1), *np.nanquantile(m, qs, axis=1), 1 - f.mean(1), ((m < 0.2) & f).sum(1) / f.sum(1), ((m > 0.8) & f).sum(1) / f.sum(1)]))
            print(f"step {min(n, i + chunk)}/{n}", flush=True)
        return np.concatenate(rows)
    names = ["mean"] + [f"q{int(q * 100):02d}" for q in qs] + ["frac_missing", "share_lt0.2", "share_gt0.8"]
    cp = per_sample(lambda i, j: deq(B[i:j, :ns]), len(samples), 100)
    acc = {"s": np.zeros(ns), "n": np.zeros(ns)}
    with h5py.File(TCGA_H5, "r") as h:
        beta = h["beta"]
        def tcga_get(i, j):  # TCGA TRAIN patients only; also accumulates the per-probe mean in the same pass
            m = np.stack([np.asarray(beta[r, :], dtype=np.float32)[tc] for r in train[i:j]]); f = np.isfinite(m)
            acc["s"] += np.where(f, m, 0).sum(0); acc["n"] += f.sum(0); return m
        tg = per_sample(tcga_get, len(train), 250)
    tsum, tn = acc["s"], acc["n"]
    tm = tsum / np.maximum(tn, 1)
    cm = np.nanmean(deq(B[:, :ns]), 0)
    ok = np.isfinite(tm) & np.isfinite(cm) & (tn > 0)
    pr = np.load(run_dir("regulatory_raw2492", 17) / "prior_logit.npy")[tc]
    summ = pd.DataFrame({"statistic": names, "cptac_mean_over_samples": cp.mean(0), "cptac_sd": cp.std(0), "tcga_train_mean_over_samples": tg.mean(0), "tcga_train_sd": tg.std(0)})
    summ.to_csv(OUT / "norm_per_sample_summary.csv", index=False)
    d = cm[ok] - tm[ok]
    res = {"n_shared_loci": int(ns), "n_cptac_samples": len(samples), "n_tcga_train_patients": len(train),
           "per_probe_mean_pearson_r": float(np.corrcoef(cm[ok], tm[ok])[0, 1]), "per_probe_mean_spearman": float(pd.Series(cm[ok]).corr(pd.Series(tm[ok]), method="spearman")),
           "per_probe_mean_diff_cptac_minus_tcga_mean": float(d.mean()), "per_probe_mean_abs_diff": float(np.abs(d).mean()),
           "per_probe_logit_mean_r_vs_prior": float(np.corrcoef(beta_to_logit(cm[ok], EPS), pr[ok])[0, 1]),
           }
    (OUT / "norm_summary.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame({"cpg_idx": shared.cpg_idx.to_numpy()[ok], "cptac_mean": cm[ok], "tcga_train_mean": tm[ok]}).to_parquet(OUT / "norm_per_probe_means.parquet")
    pd.set_option("display.width", 200); print(summ.round(4).to_string(index=False)); print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ check-tcga
def read_tcga_rows(rows):
    with h5py.File(TCGA_H5, "r") as h:
        return np.stack([np.asarray(h["beta"][r, :], dtype=np.float32) for r in rows])


def cmd_check_tcga(a):
    from cpg_repr_benchmark.data.masking import MaskingDataset
    dev = torch.device(a.device); gid = tcga_axis(); rows_out = []
    for arm in a.arms:
        rd = run_dir(arm, 17); store, cfg = make_store(arm, gid)
        prior = prior_of(arm); cols = np.load(rd / "locus_split.npz")["train_matrix_columns"]
        vrows = np.load(rd / "patient_split.npz")["validation"][: a.n]
        ds = MaskingDataset(methylation_h5=TCGA_H5, representation_store=store, prior_logit_full=prior, sample_indices=vrows, context_columns=cols,
                            target_columns=cols, panel_size=2048, mask_fractions=[0.5], seed=17001, beta_epsilon=EPS)
        ds.set_epoch(0)
        oc, ob, tcol, tb = [], [], [], []
        for row in vrows:  # column choice = the dataset's own sampling (RNG key as in MaskingDataset.__getitem__); everything below is my input path
            rng = np.random.default_rng(17001 + 0 * 1_000_003 + int(row) * 97 + 500000)
            c, v = ds._finite_sample(int(row), cols, rng, 2048)
            oc.append(c[:1024]); ob.append(v[:1024]); tcol.append(c[1024:]); tb.append(v[1024:])
        oc, ob, tcol, tb = map(np.asarray, (oc, ob, tcol, tb))
        model = load_model(arm, 17, store.dim, dev); pred = np.empty(tb.shape, np.float32)
        with torch.no_grad():
            for i in range(len(vrows)):
                pat = encode_patients(model, store.get_by_matrix_columns(oc[i])[None].astype(np.float32), ob[i][None], prior[oc[i]][None])
                lat = model.locus_adapter(torch.from_numpy(store.get_by_matrix_columns(tcol[i]).astype(np.float32)).to(dev))
                pred[i] = sig(prior[tcol[i]] + decode_delta(model, pat, lat))
        old = np.load(rd / "evaluation/validation/seen/mask_0.50/predictions.npz")
        n = len(vrows) * 1024
        assert np.array_equal(old["sample_index"][:len(vrows)], vrows) and np.array_equal(old["target_matrix_column"][:len(vrows)], tcol)
        diff = np.abs(old["prediction"][:len(vrows)] - pred).max()
        mse_new = float(np.mean((pred - tb) ** 2)); mse_old = float(np.mean((old["prediction"][:len(vrows)] - tb) ** 2))
        rows_out.append({"arm": arm, "n_val_patients": len(vrows), "max_abs_pred_diff": float(diff), "mse_mine": mse_new, "mse_stored_predictions": mse_old,
                         "target_beta_equal": bool(np.allclose(old["target"][:len(vrows)], tb))})
        print(rows_out[-1], flush=True)
        del store
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(OUT / ("check_tcga_input_path.csv" if len(a.arms) == len(ARMS) - 1 else "check_tcga_input_path_" + "_".join(a.arms) + ".csv"), index=False)  # subset runs never overwrite the 6-arm file


# ------------------------------------------------------------------ accept
def cmd_accept(a):
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device); gid = tcga_axis()
    ctrl = pd.read_parquet(D / "r45_loci/control_450k_5000_seed17.parquet"); ccpg = ctrl.cpg_idx.to_numpy(); ccol = cols_of(gid, ccpg)
    res = []
    for arm in a.arms:
        t0 = time.time(); store, cfg = make_store(arm, gid); prior = prior_of(arm); prior_of_cache["p"] = prior
        S_ = store.get_by_matrix_columns(ccol).astype(np.float32); N_ = new_embedding(arm, ccpg)
        assert S_.shape == N_.shape, (S_.shape, N_.shape)
        cos = (S_ * N_).sum(1) / np.maximum(np.linalg.norm(S_, axis=1) * np.linalg.norm(N_, axis=1), 1e-12)
        train = np.setdiff1d(np.arange(len(gid)), ccol)
        pb, pl, alpha = probe_predict(store, gid, np.concatenate([S_, N_]), train)
        n = len(ccol); r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
        row = {"arm": arm, "dim": store.dim, "cos_min": float(cos.min()), "cos_p1": float(np.quantile(cos, .01)), "cos_median": float(np.median(cos)), "frac_cos_lt_0.99": float((cos < .99).mean()),
               "probe_r_logit_stored_vs_new": r(pl[:n], pl[n:]), "probe_r_meanbeta_stored_vs_new": r(sig(pl[:n]), sig(pl[n:])),
               "probe_r_stored_vs_truth_meanbeta": r(sig(pl[:n]), sig(prior[ccol])), "probe_r_new_vs_truth_meanbeta": r(sig(pl[n:]), sig(prior[ccol]))}
        # reader predictions on TCGA validation patients; control loci as targets, observed panel from the universe without the controls
        vrows = np.load(run_dir(arm, 17) / "patient_split.npz")["validation"]
        beta = read_tcga_rows(vrows); tb = beta[:, ccol]; ok = np.isfinite(tb)
        rng = np.random.default_rng(OBS_SEED); obs = np.empty((len(vrows), N_OBS), np.int64); noctl = np.isin(np.arange(len(gid)), ccol, invert=True)
        for i in range(len(vrows)):
            fin = np.flatnonzero(np.isfinite(beta[i]) & noctl)
            obs[i] = rng.choice(fin, N_OBS, replace=False)
        ob = np.take_along_axis(beta, obs, 1)
        for seed in SEEDS:
            model = load_model(arm, seed, store.dim, dev); assert np.array_equal(prior_of(arm, seed), prior)
            ds_ = deltas_for(model, lambda c: store.get_by_matrix_columns(c.ravel()).reshape(*c.shape, -1).astype(np.float32), obs, ob, prior, S_)
            dn_ = deltas_for(model, lambda c: store.get_by_matrix_columns(c.ravel()).reshape(*c.shape, -1).astype(np.float32), obs, ob, prior, N_)
            ps_, pn_ = sig(prior[ccol][None] + ds_), sig(prior[ccol][None] + dn_)
            row[f"reader_r_pred_seed{seed}"] = r(ps_[ok], pn_[ok]); row[f"reader_r_delta_seed{seed}"] = r(ds_[ok], dn_[ok])
            row[f"reader_mse_stored_seed{seed}"] = float(np.mean((ps_[ok] - tb[ok]) ** 2)); row[f"reader_mse_new_seed{seed}"] = float(np.mean((pn_[ok] - tb[ok]) ** 2))
        row["min_r_pred_over_seeds"] = min(row[f"reader_r_pred_seed{s}"] for s in SEEDS)
        row["accepted"] = bool(row["probe_r_meanbeta_stored_vs_new"] >= 0.99 and row["min_r_pred_over_seeds"] >= 0.99)
        res.append(row); print(json.dumps(row), f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(res).to_csv(OUT / ("acceptance_" + "_".join(a.arms) + ".csv" if len(a.arms) < len(ARMS) else "acceptance.csv"), index=False)
        del store


# ------------------------------------------------------------------ probe + infer
def common(gid):
    """Everything arm-independent for the CPTAC evaluation (eval half), saved once."""
    f = OUT / "cptac_common.npz"
    samples, loci, B, ns, ph, eh, grp = cptac()
    if f.exists():
        return dict(np.load(f)), (samples, loci, B, ns, ph, eh, grp)
    shared, tgt = loci.iloc[:ns], loci.iloc[ns:]
    scol = cols_of(gid, shared.cpg_idx.to_numpy())
    Be = deq(B[eh]); bt = Be[:, ns:].copy(); bs = Be[:, :ns]
    rng = np.random.default_rng(OBS_SEED); obs = np.empty((len(eh), N_OBS), np.int64)
    for i in range(len(eh)):
        obs[i] = rng.choice(np.flatnonzero(np.isfinite(bs[i])), N_OBS, replace=False)
    ob = np.take_along_axis(bs, obs, 1)
    # oracle prior: mean beta of each new CpG on the other (prior) half; sorted-by-block target order is applied in analyze
    bp = deq(B[ph][:, ns:]); mp = np.nanmean(bp, 0)
    z = dict(obs_cols=scol[obs], obs_beta=ob, target_beta=bt, eval_rows=eh, prior_half_rows=ph, oracle_logit=beta_to_logit(mp, EPS),
             oracle_mean_beta=mp, global_logit=np.array(global_logit()), target_cpg_idx=tgt.cpg_idx.to_numpy())
    OUT.mkdir(parents=True, exist_ok=True); np.savez(f, **z)
    return z, (samples, loci, B, ns, ph, eh, grp)


def cmd_probe(a):
    gid = tcga_axis(); z, (samples, loci, B, ns, *_r) = common(gid); tgt = loci.iloc[ns:]
    for arm in a.arms:
        f = OUT / f"probe_{arm}.npz"
        if f.exists():
            continue
        t0 = time.time(); store, _ = make_store(arm, gid); prior_of_cache["p"] = prior_of(arm)
        pb, pl, alpha = probe_predict(store, gid, new_embedding(arm, tgt.cpg_idx.to_numpy()), np.arange(len(gid)))
        np.savez(f, probe_beta_logit=pb, probe_logit=pl, alpha=alpha)
        mo = z["oracle_mean_beta"]; ok = np.isfinite(mo)
        print(arm, "probe vs CPTAC prior-half mean beta r =", float(np.corrcoef(sig(pl)[ok], mo[ok])[0, 1]), "alpha", alpha, f"{time.time() - t0:.0f}s", flush=True)
        del store


def cmd_infer(a):
    dev = torch.device(a.device); gid = tcga_axis(); z, (samples, loci, B, ns, *_r) = common(gid); tgt = loci.iloc[ns:]
    jobs = [(arm, s) for arm in a.arms for s in SEEDS]; k = 0
    for arm in a.arms:
        store = None
        for seed in SEEDS:
            k += 1; f = OUT / "infer" / arm / f"seed_{seed}.npz"
            if f.exists():
                print(f"step {k}/{len(jobs)} skip", flush=True); continue
            t0 = time.time()
            if store is None:
                store, _ = make_store(arm, gid); prior = prior_of(arm); temb = new_embedding(arm, tgt.cpg_idx.to_numpy())
            assert np.array_equal(prior_of(arm, seed), prior)
            model = load_model(arm, seed, store.dim, dev)
            delta = deltas_for(model, lambda c: store.get_by_matrix_columns(c.ravel()).reshape(*c.shape, -1).astype(np.float32), z["obs_cols"], z["obs_beta"], prior, temb)
            delta[~np.isfinite(z["target_beta"])] = np.nan
            f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, delta=delta)
            print(f"{arm} seed {seed} done {time.time() - t0:.0f}s", flush=True); print(f"step {k}/{len(jobs)}", flush=True)
            del model


# ------------------------------------------------------------------ analyze
def mac_pcc(pred, tgt):
    """Mean over CpGs (columns) of the per-CpG Pearson r over samples (reconstruction_metrics / Table 2 definition; nan r skipped)."""
    ok = np.isfinite(tgt); n = ok.sum(0)
    p = np.where(ok, pred, 0.0); t = np.where(ok, tgt, 0.0)
    mp, mt = p.sum(0) / np.maximum(n, 1), t.sum(0) / np.maximum(n, 1)
    dp, dt = np.where(ok, pred - mp, 0), np.where(ok, tgt - mt, 0)
    den = np.sqrt((dp ** 2).sum(0) * (dt ** 2).sum(0))
    r = np.where((n >= 2) & (den > 0), (dp * dt).sum(0) / np.where(den > 0, den, 1), np.nan)
    return float(np.nanmean(r))


def cmd_analyze(a):
    gid = tcga_axis(); z, (samples, loci, B, ns, ph, eh, grp) = common(gid); tgt = loci.iloc[ns:].reset_index(drop=True)
    blk = (tgt.chr.astype(str) + ":" + (tgt.pos // 1_000_000).astype(str)).to_numpy()
    order = np.argsort(blk, kind="stable"); blk_s = blk[order]
    starts = np.flatnonzero(np.r_[True, blk_s[1:] != blk_s[:-1]]); Bn = len(starts); P = len(eh)
    T = z["target_beta"][:, order]; fin = np.isfinite(T)
    cell = lambda m: np.add.reduceat(np.where(fin, m, 0.0), starts, axis=1)          # (P, Bn) sums of an entrywise statistic
    Ncell = cell(np.ones_like(T)); pw, bw = GC.weights(P, Bn, a.replicates, a.seed)
    boot = lambda c: np.sum((pw @ c) * bw, 1); nb = boot(Ncell); Nt = Ncell.sum()
    tissue = grp[eh]
    gl = np.full(T.shape[1], float(z["global_logit"])); orc = z["oracle_logit"][order]; mo = z["oracle_mean_beta"][order]
    orc = np.where(np.isfinite(orc), orc, gl)                                         # new loci with no prior-half value fall back to the global prior (counted below)
    n_fallback = int((~np.isfinite(z["oracle_logit"])).sum())
    cse = lambda pr: cell((pr - T) ** 2)
    ref = {"global": cse(sig(gl)[None]), "oracle": cse(sig(orc)[None])}
    ref_mse = {k: c.sum() / Nt for k, c in ref.items()}
    rows, tis, prior_rows, cells, preds = [], [], [], {}, {}
    arms = [x for x in a.arms if all((OUT / "infer" / x / f"seed_{s}.npz").exists() for s in SEEDS)]
    for arm in arms:
        pz = np.load(OUT / f"probe_{arm}.npz"); pl = pz["probe_logit"][order]
        pc = cse(sig(pl)[None]); prior_rows.append({"arm": arm, "prior": "probe", "mse": pc.sum() / Nt,
                                                    "probe_r_vs_oracle_halfmean": float(np.corrcoef(sig(pl)[np.isfinite(mo)], mo[np.isfinite(mo)])[0, 1])})
        for s in SEEDS:
            d = np.load(OUT / "infer" / arm / f"seed_{s}.npz")["delta"][:, order]
            for var, pr in (("probe", pl), ("global", gl), ("oracle", orc)):
                p = sig(pr[None] + d); c = cse(p); cells[(arm, s, var)] = c
                m = c.sum() / Nt; mb = boot(c) / nb
                # skill vs the global prior-only baseline and vs the probe prior-only baseline of this arm
                r = {"arm": arm, "label": LABEL[arm], "seed": s, "prior": var, "mse": m, "mse_ci_lo": np.quantile(mb, .025), "mse_ci_hi": np.quantile(mb, .975),
                     "skill_vs_global_prior": 1 - m / ref_mse["global"], "skill_vs_probe_prior": 1 - m / (pc.sum() / Nt), "skill_vs_oracle_prior": 1 - m / ref_mse["oracle"],
                     "mac_pcc": mac_pcc(np.where(fin, p, np.nan), np.where(fin, T, np.nan))}
                rows.append(r)
                if var == "probe":
                    for t in sorted(set(tissue)):
                        mk = tissue == t; nt = Ncell[mk].sum()
                        mt_ = c[mk].sum() / nt; mg = ref["global"][mk].sum() / nt; mp_ = pc[mk].sum() / nt
                        tis.append({"arm": arm, "seed": s, "tissue": t, "n_samples": int(mk.sum()), "mse": mt_, "skill_vs_global_prior": 1 - mt_ / mg, "skill_vs_probe_prior": 1 - mt_ / mp_,
                                    "mac_pcc": mac_pcc(np.where(fin, p, np.nan)[mk], np.where(fin, T, np.nan)[mk]), "mse_global_prior": mg, "mse_probe_prior": mp_})
    R = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); R.to_csv(OUT / "results_per_seed.csv", index=False)
    agg = R.groupby(["arm", "label", "prior"]).agg(mse=("mse", "mean"), mse_ci_lo=("mse_ci_lo", "mean"), mse_ci_hi=("mse_ci_hi", "mean"), skill_vs_global_prior=("skill_vs_global_prior", "mean"),
                                                   skill_vs_probe_prior=("skill_vs_probe_prior", "mean"), skill_vs_oracle_prior=("skill_vs_oracle_prior", "mean"),
                                                   mac_pcc=("mac_pcc", "mean"), mac_pcc_seed_sd=("mac_pcc", "std"), mse_seed_sd=("mse", "std")).reset_index()
    agg.to_csv(OUT / "results.csv", index=False)
    pr = pd.DataFrame(prior_rows); pr.to_csv(OUT / "prior_only.csv", index=False)
    pd.DataFrame(tis).to_csv(OUT / "per_tissue_per_seed.csv", index=False)
    pd.DataFrame(tis).groupby(["arm", "tissue"]).mean(numeric_only=True).drop(columns="seed").reset_index().to_csv(OUT / "per_tissue.csv", index=False)
    refs = {"n_eval_samples": P, "n_targets": int(T.shape[1]), "n_entries": int(Nt), "n_blocks": Bn, "mse_global_prior_only": ref_mse["global"], "mse_oracle_prior_only": ref_mse["oracle"],
            "oracle_fallback_loci": n_fallback, "arms_analysed": arms, "replicates": a.replicates, "bootstrap_seed": a.seed}
    # paired contrasts (primary = reader + probe prior), relative dMSE with bootstrap over samples x 1-Mb blocks
    pairs = [(x, "cpgpt_large_locus", "S2F vs CpGPT") for x in ("alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native")] + \
            [("ntv3_post_latent_native", "ntv3_pre_latent_native", "NTv3-post vs NTv3-pre"), ("regulatory_raw2492", "cpgpt_large_locus", "ENCODE vs CpGPT (extra)"),
             ("deepcpg_dna_locus", "cpgpt_large_locus", "DeepCpG vs CpGPT (extra, R56)"), ("caduceus_ph_locus", "cpgpt_large_locus", "Caduceus vs CpGPT (extra, R56)"),
             ("caduceus_ph_locus", "ntv3_pre_latent_native", "Caduceus vs NTv3-pre (extra, R56)")] + PAIRS_EXTRA
    crow = []
    for x, y, fam in pairs:
        if x not in arms or y not in arms:
            continue
        for var in ("probe", "global"):
            ests = []
            for s in SEEDS:
                ca, cb = cells[(x, s, var)], cells[(y, s, var)]
                ests.append(((ca.sum() - cb.sum()) / Nt, cb.sum() / Nt, (boot(ca) - boot(cb)) / nb, boot(cb) / nb))
            for tag, e in [(str(s), ests[i]) for i, s in enumerate(SEEDS)] + [("mean", tuple(np.mean([q[i] for q in ests], 0) for i in range(4)))]:
                dd, base, de, be = e; ci, p = GC.ci_p(dd, de); rci, _ = GC.ci_p(dd / base, de / be)
                crow.append({"contrast": fam, "arm": x, "reference": y, "prior": var, "seed": tag, "delta_mse": dd, "delta_mse_ci_lo": ci[0], "delta_mse_ci_hi": ci[1], "rel_delta_mse": dd / base,
                             "rel_ci_lo": rci[0], "rel_ci_hi": rci[1], "p_boot": p})
    C = pd.DataFrame(crow); C.to_csv(OUT / "contrasts.csv", index=False)
    (OUT / "analysis_meta.json").write_text(json.dumps(refs, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(json.dumps(refs, indent=1, default=float)); print(pr.round(5).to_string(index=False)); print(agg.round(5).to_string(index=False))
    if len(C):
        print(C[C.seed == "mean"].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("norm", cmd_norm), ("check-tcga", cmd_check_tcga), ("accept", cmd_accept), ("probe", cmd_probe), ("infer", cmd_infer), ("analyze", cmd_analyze)):
        p = sub.add_parser(n); p.add_argument("--arms", nargs="*", default=ARMS); p.add_argument("--device", default="cuda"); p.add_argument("--n", type=int, default=918)
        p.add_argument("--replicates", type=int, default=2000); p.add_argument("--seed", type=int, default=17); p.set_defaults(fn=f)
    a = ap.parse_args(); torch.set_num_threads(4); a.fn(a)
