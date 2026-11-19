#!/usr/bin/env python3
"""R10 follow-up: re-evaluate the finished unseen-chr20-22 checkpoints with a better prior on the held-out loci.

How the prior enters the network (models/model.py): pred = sigmoid(prior_logit[target] + delta(patient, target_locus_embedding)).
`delta` never sees the target prior; the prior also defines the observed residual at CONTEXT loci (train loci, left untouched here).
So swapping the prior of the TARGET (held-out) loci at inference only changes the additive offset: delta is computed once and
reused for every prior variant. Variants on the unseen_locus view (validation patients only, test never touched):
  global       prior of the original run (constant: global train mean)  -> must reproduce the stored summary.json
  probe_beta   ridge probe of the embedding -> train-patient mean beta (clipped, then logit)
  probe_logit  same probe, regressing logit(mean beta) directly
  oracle       true train-patient mean beta of the held-out loci (UPPER BOUND, uses held-out labels of TRAIN patients)
The probe is fitted only on the run's train loci (no chr20-22 beta) against train-patient means (prior_logit.npy of the run).
  python scripts/hal/r10_probe_prior_eval.py [--smoke] [--arms a b] [--fractions 0.5 ...]
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

import state_info_common as S  # ridge_fold (self-checked vs cp.ridge_blocked_cv), ROOT, mean_beta_decodability as S.M
from cpg_repr_benchmark.data.chromosomes import chromosome_by_cpg
from cpg_repr_benchmark.data.masking import MaskFractionBatchSampler, MaskingDataset
from cpg_repr_benchmark.data.methylation import read_axis
from cpg_repr_benchmark.evaluation.metrics import reconstruction_metrics
from cpg_repr_benchmark.models.model import MaskedMethylomeReconstructor
from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore
from cpg_repr_benchmark.representations.resolver import resolve_representation
from cpg_repr_benchmark.training.priors import beta_to_logit

ROOT = S.ROOT
BENCH = ROOT / "outputs/unseen_chr20_22/benchmark/masking/tcga_array_genomewide"
OUT = ROOT / "outputs/unseen_chr20_22/probe_prior"
ARMS = ["alphagenome_locus", "ntv3_post_latent_native", "enformer_latent_native", "regulatory_raw2492", "cpgpt_locus_large",
        "ntv3_pre_latent_native", "caduceus_ph_locus", "deepcpg_dna_locus"]
EPS = 1e-4
HELDOUT_FOLD = 99  # pseudo fold for chr20-22 rows in S.ridge_fold: their features are predicted, their targets (zeros) are never used


SEED = 17


def run_dir(arm):
    done = sorted(glob.glob(str(BENCH / arm / f"native_frozen/seed_{SEED}/*/evaluation/validation/summary.json")))
    assert len(done) == 1, f"{arm}: expected exactly one finished run, got {done}"
    return Path(done[0]).parents[2]


def fit_probe(store, cpg_ids, registry, train_cols, held_cols, prior_logit, cache):
    """Ridge predictions (beta-mean target and logit-mean target) for the held-out loci, fitted on train loci only."""
    if cache.exists():
        z = np.load(cache)
        return z["beta"], z["logit"], z["alpha"]
    chrom = np.asarray(chromosome_by_cpg(cpg_ids, registry))
    assert not np.isin(chrom[train_cols], ["chr20", "chr21", "chr22"]).any(), "train loci contain chr20-22"
    cols = np.concatenate([train_cols, held_cols])
    fold = np.concatenate([S.M.folds_for(chrom[train_cols]), np.full(len(held_cols), HELDOUT_FOLD)])
    y_logit = prior_logit[train_cols].astype(np.float64)
    Y = np.zeros((len(cols), 2)); Y[:len(train_cols), 0] = 1 / (1 + np.exp(-y_logit)); Y[:len(train_cols), 1] = y_logit
    X = store.get_by_matrix_columns(cols).astype(np.float32)
    te, pred, alpha = S.ridge_fold(X, Y, fold, HELDOUT_FOLD)
    assert (te == np.arange(len(train_cols), len(cols))).all()
    lo, hi = beta_to_logit(np.array([EPS]), EPS)[0], beta_to_logit(np.array([1 - EPS]), EPS)[0]
    p_beta = beta_to_logit(pred[:, 0], EPS)  # clip to [eps, 1-eps] then logit
    p_logit = np.clip(pred[:, 1], lo, hi)
    np.savez(cache, beta=p_beta, logit=p_logit, alpha=alpha)
    return p_beta, p_logit, alpha


def oracle_prior(cpg_ids, train_cols, held_cols, prior_logit, patient_train, fallback):
    """True train-patient mean beta of the held-out loci (precomputed target file, train patients only), as logit."""
    t = np.load(ROOT / "outputs/mean_beta_decodability_v1/target_train_mean_beta.npz")
    assert np.array_equal(np.sort(t["train_rows"]), np.sort(patient_train)), "target file uses other train patients"
    o = np.argsort(t["cpg_idx"])
    def lookup(cols):
        return t["mean"][o[np.searchsorted(t["cpg_idx"][o], cpg_ids[cols])]]
    chk = np.random.default_rng(0).choice(train_cols, 5000, replace=False)  # same quantity as the run's own prior on train loci
    m = lookup(chk); ok = np.isfinite(m)
    assert np.abs(beta_to_logit(m[ok], EPS) - prior_logit[chk][ok]).max() < 1e-3, "oracle means differ from the run's train prior"
    m = lookup(held_cols); bad = ~np.isfinite(m)
    out = np.where(bad, fallback, beta_to_logit(np.where(bad, 0.5, m), EPS))
    return out.astype(np.float32), int(bad.sum())


@torch.no_grad()
def evaluate(model, store, matrix_path, prior, rows, train_cols, held_cols, variants, cfg, fraction):
    ds = MaskingDataset(methylation_h5=matrix_path, representation_store=store, prior_logit_full=prior, sample_indices=rows,
                        context_columns=train_cols, target_columns=held_cols, panel_size=int(cfg["evaluation"]["panel_size"]),
                        mask_fractions=[fraction], seed=int(cfg["evaluation"]["mask_seed"]), beta_epsilon=float(cfg["training"]["beta_epsilon"]))
    ds.set_epoch(0)
    loader = DataLoader(ds, batch_sampler=MaskFractionBatchSampler(ds, int(cfg["evaluation"]["batch_size"]), shuffle=False), num_workers=0)
    delta, target, cols = [], [], []
    for b in loader:
        patient = model.encode_patient(b["observed_locus"].float(), b["observed_residual"], b["observed_valid"])
        # prior-independent part of decode_targets, computed once
        delta.append(model.decoder(patient, model.locus_adapter(b["target_locus"].float())).numpy())
        target.append(b["target_beta"].numpy()); cols.append(b["target_matrix_column"].numpy())
    delta, target, cols = (np.concatenate(x) for x in (delta, target, cols))
    rows_out, mse_global = [], None
    for name, vec in variants.items():
        p_logit = vec[cols]
        pred = 1 / (1 + np.exp(-(p_logit + delta)))
        prior_pred = 1 / (1 + np.exp(-p_logit))
        m = reconstruction_metrics(pred, target, prior_pred, target_matrix_column=cols)
        if name == "global":
            mse_global = m["prior_mse"]
        rows_out.append(dict(prior=name, mask_fraction=fraction, mse=m["mse"], mae=m["mae"], mac_pcc=m["mac_pcc"], mas_pcc=m["mas_pcc"],
                             skill_vs_own_prior=m["skill_vs_prior"], prior_only_mse=m["prior_mse"],
                             prior_only_mae=float(np.abs(prior_pred - target).mean()), n_pairs=m["n_pairs"]))
    for r in rows_out:
        r["skill_vs_global_prior"] = 1 - r["mse"] / mse_global
    return rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--fractions", nargs="*", type=float, default=[0.5])
    ap.add_argument("--seed", type=int, default=17)  # training seed of the R10 run; outputs for seed != 17 go to probe_prior/seed_<s>
    a = ap.parse_args()
    global SEED; SEED = a.seed
    torch.set_num_threads(4)
    out = OUT / ("smoke" if a.smoke else "") / (f"seed_{a.seed}" if a.seed != 17 else ""); out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        a.arms = a.arms[:1]
    for k, arm in enumerate(a.arms, 1):
        t0 = time.time(); rd = run_dir(arm)
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        matrix_path = ROOT / cfg["dataset"]["methylation_h5"]; registry = ROOT / cfg["dataset"]["cpg_registry"]
        cpg_ids, _ = read_axis(matrix_path)
        info = resolve_representation(cfg["representation"], registry_path=registry, run_dir=rd, repo_root=ROOT, write_manifest=False)
        store = HDF5RepresentationStore(info.store_path, cpg_ids, id_key=info.id_key, embedding_key=info.embedding_key)
        prior = np.load(rd / "prior_logit.npy"); ls = np.load(rd / "locus_split.npz"); ps = np.load(rd / "patient_split.npz")
        train_cols, held_cols = ls["train_matrix_columns"], ls["heldout_matrix_columns"]
        assert len(np.intersect1d(train_cols, held_cols)) == 0 and len(held_cols) == 19800
        assert np.unique(prior[held_cols]).size == 1, "held-out prior of the original run is not constant"
        rows = ps["validation"]  # validation patients only; ps["test"] is never read
        if a.smoke:  # shortcut: subsets, exercises every code path; numbers are not results
            rng = np.random.default_rng(0)
            train_cols = np.sort(rng.choice(train_cols, 20000, replace=False)); held_cols = held_cols[:2000]; rows = rows[:40]
        p_beta, p_logit, alpha = fit_probe(store, cpg_ids, registry, train_cols, held_cols, prior, out / f"probe_{arm}.npz")
        orc, n_nan = oracle_prior(cpg_ids, train_cols, held_cols, prior, ps["train"], float(prior[held_cols][0]))
        sig = lambda z: 1 / (1 + np.exp(-z))
        truth = sig(orc.astype(np.float64)); var = ((truth - truth.mean()) ** 2).sum()
        quality = {"n_heldout_loci": len(held_cols), "oracle_nan_fallback": n_nan, "ridge_alpha_beta_logit": [float(x) for x in alpha]}
        for n, p in (("probe_beta", p_beta), ("probe_logit", p_logit)):  # held-out chr20-22: probe vs true train mean beta
            quality[n] = {"r2_beta": float(1 - ((truth - sig(p)) ** 2).sum() / var), "mae_beta": float(np.abs(truth - sig(p)).mean()),
                          "pearson_beta": float(np.corrcoef(truth, sig(p))[0, 1])}
        variants = {"global": prior}
        for n, v in (("probe_beta", p_beta), ("probe_logit", p_logit), ("oracle", orc)):
            variants[n] = prior.copy(); variants[n][held_cols] = v
        model = MaskedMethylomeReconstructor(raw_locus_dim=store.dim, **{k2: int(cfg["model"][k2]) for k2 in
                                             ("locus_latent_dim", "token_dim", "patient_dim", "hidden_dim")})
        model.load_state_dict(torch.load(rd / "checkpoints/best.pt", map_location="cpu")["model"]); model.eval()
        res = []
        for f in a.fractions:
            res += evaluate(model, store, matrix_path, prior, rows, train_cols, held_cols, variants, cfg, f)
        if not a.smoke:  # self-check: the unchanged prior reproduces the stored (GPU) evaluation of the run
            ref = json.loads((rd / "evaluation/validation/summary.json").read_text())["evaluation"]["unseen_locus"]
            for r in res:
                if r["prior"] == "global":
                    s = ref[f"mask_{r['mask_fraction']:.2f}"]
                    assert abs(r["mse"] - s["mse"]) < 2e-4 and abs(r["mac_pcc"] - s["mac_pcc"]) < 5e-3 and r["n_pairs"] == s["n_pairs"], (r, s)
            print(arm, "reproduction of stored unseen_locus metrics ok", flush=True)
        (out / f"{arm}.json").write_text(json.dumps({"arm": arm, "run_dir": str(rd), "probe_quality": quality, "results": res}, indent=2))
        print(arm, json.dumps(quality), f"{time.time() - t0:.0f}s", flush=True)
        print(f"step {k}/{len(a.arms)}", flush=True)
    summarise(out)


def summarise(out):
    import pandas as pd
    rows, qual = [], []
    for f in sorted(out.glob("*.json")):
        d = json.loads(f.read_text())
        rows += [{"arm": d["arm"], **r} for r in d["results"]]
        qual += [{"arm": d["arm"], "probe": n, **v} for n, v in d["probe_quality"].items() if isinstance(v, dict)]
    R = pd.DataFrame(rows); R.to_csv(out / "results.csv", index=False)
    pd.DataFrame(qual).to_csv(out / "probe_quality.csv", index=False)
    (out / "summary.md").write_text("# R10 probe-prior re-evaluation (unseen_locus, validation patients)\n\n```\n" + R.round(4).to_string(index=False)
                                    + "\n```\n\nProbe quality on held-out loci:\n\n```\n" + pd.DataFrame(qual).round(4).to_string(index=False) + "\n```\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
