#!/usr/bin/env python3
"""R42: held-out-loci readers (chr20-22 withheld from reader training, R10 protocol) evaluated on the TEST patients. Inference only, CPU.

Same code path as scripts/hal/r10_probe_prior_eval.py (global / probe_beta / probe_logit / oracle prior of the held-out loci, cached
probes fitted on train loci + train-patient means only, mask 0.50, mask seed 17001, panels of 2,048 -> 1,024 held-out targets per patient),
with patient_split['test'] instead of ['validation'], plus bootstrap CIs. Scheme of the paper's test statistics (gse90496_contrasts.py /
encode_atlas.statistics): resample patients (TCGA patient id) and 1-Mb blocks (chr:pos//1e6 of loci.parquet) of the held-out CpGs,
2,000 replicates, RNG seed 17. Reported three ways from the same draws: patients only, blocks only, crossed (joint = paper convention).
  --view validation  dry run: reproduces the stored validation numbers (self-check), writes to test_eval/dryrun_validation/
  --view test        the one-shot test evaluation; refuses to overwrite an existing per-run json.
  python scripts/hal/r42_test_eval.py --view {validation,test} [--arms ...] [--seeds 17 42 97]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
from torch.utils.data import DataLoader

import r10_probe_prior_eval as R
from gse90496_contrasts import weights  # same RNG stream as statistics.paired_bootstrap
from cpg_repr_benchmark.data.masking import MaskFractionBatchSampler, MaskingDataset
from cpg_repr_benchmark.data.methylation import read_axis
from cpg_repr_benchmark.data.splits import patient_id
from cpg_repr_benchmark.evaluation.metrics import reconstruction_metrics
from cpg_repr_benchmark.models.model import MaskedMethylomeReconstructor
from cpg_repr_benchmark.representations.hdf5_store import HDF5RepresentationStore
from cpg_repr_benchmark.representations.resolver import resolve_representation

ROOT = R.ROOT
OUTDIR = ROOT / "outputs/unseen_chr20_22/test_eval"
SEEDS_BY_ARM = {"cpgpt_locus_large": (17, 42, 97), "alphagenome_locus": (17, 42, 97), "ntv3_pre_latent_native": (17, 42, 97)}
FRACTION, REPS, BOOT_SEED = 0.5, 2000, 17
sig = lambda z: 1 / (1 + np.exp(-z))


@torch.no_grad()
def collect(model, store, matrix_path, prior, rows, train_cols, held_cols, cfg):
    ds = MaskingDataset(methylation_h5=matrix_path, representation_store=store, prior_logit_full=prior, sample_indices=rows,
                        context_columns=train_cols, target_columns=held_cols, panel_size=int(cfg["evaluation"]["panel_size"]),
                        mask_fractions=[FRACTION], seed=int(cfg["evaluation"]["mask_seed"]), beta_epsilon=float(cfg["training"]["beta_epsilon"]))
    ds.set_epoch(0)
    loader = DataLoader(ds, batch_sampler=MaskFractionBatchSampler(ds, int(cfg["evaluation"]["batch_size"]), shuffle=False), num_workers=0)
    out = {k: [] for k in ("delta", "target", "col", "row")}
    for b in loader:
        patient = model.encode_patient(b["observed_locus"].float(), b["observed_residual"], b["observed_valid"])
        out["delta"].append(model.decoder(patient, model.locus_adapter(b["target_locus"].float())).numpy())
        out["target"].append(b["target_beta"].numpy()); out["col"].append(b["target_matrix_column"].numpy()); out["row"].append(b["sample_index"].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


class Boot:
    """Patient x 1-Mb-block bootstrap of the metrics; one draw table shared by all arms/priors (paired)."""

    def __init__(self, d, names, locus_table):
        self.shape = d["target"].shape
        pat = np.asarray([patient_id(names[r]) for r in d["row"]])
        self.P_names, pi = np.unique(pat, return_inverse=True)
        col = d["col"]; ucol, ci = np.unique(col.ravel(), return_inverse=True)
        reg = locus_table.iloc[ucol]
        blk = reg["chr"].astype(str).to_numpy() + ":" + (reg["pos"].to_numpy() // 1_000_000).astype(str)
        assert set(reg["chr"].astype(str)) <= {"chr20", "chr21", "chr22", "20", "21", "22"}, "held-out loci outside chr20-22"
        self.blocks, cb = np.unique(blk, return_inverse=True)
        self.P, self.B, self.C = len(self.P_names), len(self.blocks), len(ucol)
        self.pi = np.broadcast_to(pi[:, None], self.shape).ravel(); self.ci = ci; self.cb = cb; self.bi = cb[ci]
        self.pw, self.bw = weights(self.P, self.B, REPS, BOOT_SEED)
        one_p, one_b = np.ones((1, self.P)), np.ones((1, self.B))
        self.schemes = {"pat": (self.pw, np.ones_like(self.bw)), "blk": (np.broadcast_to(one_p, self.pw.shape), self.bw), "both": (self.pw, self.bw)}
        self.flat = self.pi * self.B + self.bi
        self.N = self.cell(np.ones(len(self.flat)))
        y = d["target"].ravel().astype(np.float64)
        self.X = lambda v: sp.csr_matrix((v, (self.ci, self.pi)), shape=(self.C, self.P))  # C x P
        self.W, self.Sy, self.Syy = self.persum(np.ones_like(y)), self.persum(y), self.persum(y * y)  # per-CpG sums (point, pw)
        self.y = y

    def cell(self, v):
        return np.bincount(self.flat, weights=v, minlength=self.P * self.B).reshape(self.P, self.B)

    def boot_cells(self, v):  # {scheme: (R,) weighted mean of v}
        c = self.cell(v)
        return {k: ((p @ c) * b).sum(1) / ((p @ self.N) * b).sum(1) for k, (p, b) in self.schemes.items()}

    def persum(self, v):  # (point (C,), boot (C,R)) per-CpG sums over patients
        return self.X(v) @ np.ones(self.P), self.X(v) @ self.pw.T

    @staticmethod
    def corr(W, Sy, Syy, Sx, Sxx, Sxy):
        with np.errstate(all="ignore"):
            mx, my = Sx / W, Sy / W
            vx, vy = Sxx / W - mx ** 2, Syy / W - my ** 2
            r = (Sxy / W - mx * my) / np.sqrt(vx * vy)
        return np.where((W >= 2) & (vx > 1e-12) & (vy > 1e-12), r, np.nan)

    def mac(self, x):
        x = x.ravel().astype(np.float64)
        s = [self.persum(v) for v in (x, x * x, x * self.y)]
        pt = self.corr(self.W[0], self.Sy[0], self.Syy[0], s[0][0], s[1][0], s[2][0])
        bt = self.corr(self.W[1], self.Sy[1], self.Syy[1], s[0][1], s[1][1], s[2][1])  # (C,R)
        ok = np.isfinite(bt)
        bw_c = self.bw[:, self.cb]  # (R,C)
        v = np.where(ok, bt, 0.0).T
        okp = np.isfinite(pt); ptz = np.where(okp, pt, 0.0)
        return float(np.nanmean(pt)), {
            "pat": v.sum(1) / ok.sum(0),
            "both": (v * bw_c).sum(1) / (ok.T * bw_c).sum(1),
            "blk": (ptz[None] * bw_c).sum(1) / (okp[None] * bw_c).sum(1)}


def ci(v):
    return [float(x) for x in np.quantile(v[np.isfinite(v)], [0.025, 0.975])]


def run_arm(arm, seed, view, names, locus_table):
    t0 = time.time(); R.SEED = seed; rd = R.run_dir(arm)
    cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
    matrix_path = ROOT / cfg["dataset"]["methylation_h5"]; registry = ROOT / cfg["dataset"]["cpg_registry"]
    cpg_ids, _ = read_axis(matrix_path)
    info = resolve_representation(cfg["representation"], registry_path=registry, run_dir=rd, repo_root=ROOT, write_manifest=False)
    store = HDF5RepresentationStore(info.store_path, cpg_ids, id_key=info.id_key, embedding_key=info.embedding_key)
    prior = np.load(rd / "prior_logit.npy"); ls = np.load(rd / "locus_split.npz"); ps = np.load(rd / "patient_split.npz")
    train_cols, held_cols = ls["train_matrix_columns"], ls["heldout_matrix_columns"]
    assert len(held_cols) == 19800 and len(np.intersect1d(train_cols, held_cols)) == 0
    rows = ps[view]
    assert not np.intersect1d(ps["test"], np.concatenate([ps["train"], ps["validation"]])).size and len(rows) == 918
    cache = R.OUT / (f"seed_{seed}" if seed != 17 else "") / f"probe_{arm}.npz"
    assert cache.exists(), f"probe cache {cache} missing (probe is never refitted here)"
    p_beta, p_logit, _ = R.fit_probe(store, cpg_ids, registry, train_cols, held_cols, prior, cache)
    orc, _ = R.oracle_prior(cpg_ids, train_cols, held_cols, prior, ps["train"], float(prior[held_cols][0]))
    variants = {"global": prior}
    for n, v in (("probe_beta", p_beta), ("probe_logit", p_logit), ("oracle", orc)):
        variants[n] = prior.copy(); variants[n][held_cols] = v
    model = MaskedMethylomeReconstructor(raw_locus_dim=store.dim, **{k: int(cfg["model"][k]) for k in ("locus_latent_dim", "token_dim", "patient_dim", "hidden_dim")})
    model.load_state_dict(torch.load(rd / "checkpoints/best.pt", map_location="cpu")["model"]); model.eval()
    d = collect(model, store, matrix_path, prior, rows, train_cols, held_cols, cfg)
    B = Boot(d, names, locus_table)
    res, base = [], {}
    for name, vec in variants.items():
        pl = vec[d["col"]]; pred = sig(pl + d["delta"]); pp = sig(pl)
        m = reconstruction_metrics(pred, d["target"], pp, target_matrix_column=d["col"])
        se, sep = ((pred - d["target"]) ** 2).ravel().astype(np.float64), ((pp - d["target"]) ** 2).ravel().astype(np.float64)
        ae = np.abs(pred - d["target"]).ravel().astype(np.float64)
        bm, bp, ba = B.boot_cells(se), B.boot_cells(sep), B.boot_cells(ae)
        mac_pt, bmac = B.mac(pred)
        assert abs(mac_pt - m["mac_pcc"]) < 1e-5, (mac_pt, m["mac_pcc"])
        if name == "global":
            base = dict(mse=m["mse"], prior_mse=m["prior_mse"], boot_prior=bp)
        r = dict(arm=arm, seed=seed, view=view, prior=name, mask_fraction=FRACTION, mse=m["mse"], mae=m["mae"], mac_pcc=m["mac_pcc"], mas_pcc=m["mas_pcc"],
                 skill_vs_own_prior=m["skill_vs_prior"], prior_only_mse=m["prior_mse"], prior_only_mae=float(np.abs(pp - d["target"]).mean()),
                 n_pairs=m["n_pairs"], skill_vs_global_prior=1 - m["mse"] / base["prior_mse"], n_patients=B.P, n_blocks=B.B)
        for k in B.schemes:
            for stat, b in (("mac_pcc", bmac[k]), ("skill_vs_global_prior", 1 - bm[k] / base["boot_prior"][k]), ("mae", ba[k]), ("mse", bm[k])):
                r[f"{stat}_ci_{k}_lo"], r[f"{stat}_ci_{k}_hi"] = ci(b)
        res.append(r)
    if view == "validation":  # dry-run self-check against the stored validation evaluation of the run
        ref = json.loads((rd / "evaluation/validation/summary.json").read_text())["evaluation"]["unseen_locus"]["mask_0.50"]
        g = res[0]; assert abs(g["mse"] - ref["mse"]) < 2e-4 and abs(g["mac_pcc"] - ref["mac_pcc"]) < 5e-3 and g["n_pairs"] == ref["n_pairs"], (g, ref)
        print(arm, seed, "reproduction of stored validation metrics ok", flush=True)
    print(arm, seed, view, f"{time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=["validation", "test"]); ap.add_argument("--arms", nargs="*", default=R.ARMS)
    ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = OUTDIR / ("dryrun_validation" if a.view == "validation" else ""); (out / "runs").mkdir(parents=True, exist_ok=True)
    cfg0 = yaml.safe_load(next((R.BENCH / "alphagenome_locus").glob("native_frozen/seed_17/*/resolved_config.yaml")).read_text())
    _, names = read_axis(ROOT / cfg0["dataset"]["methylation_h5"])
    locus_table = pd.read_parquet(ROOT / "outputs/encode_atlas_v1/loci.parquet")  # block convention of the paper's test statistics
    jobs = [(arm, s) for arm in a.arms for s in (a.seeds or SEEDS_BY_ARM.get(arm, (17,))) if s in SEEDS_BY_ARM.get(arm, (17,))]
    for k, (arm, s) in enumerate(jobs, 1):
        f = out / "runs" / f"{arm}__seed{s}.json"
        if f.exists():
            raise SystemExit(f"{f} exists: each evaluation runs once, never overwritten")
        f.write_text(json.dumps(run_arm(arm, s, a.view, names, locus_table), indent=1))
        print(f"step {k}/{len(jobs)}", flush=True)
    rows = [r for f in sorted((out / "runs").glob("*.json")) for r in json.loads(f.read_text())]
    df = pd.DataFrame(rows); df.to_csv(out / ("summary_test.csv" if a.view == "test" else "summary_validation_dryrun.csv"), index=False)
    if a.view == "test":  # next to the validation values (summary_probe_prior.csv, same arms/priors/seeds)
        v = pd.read_csv(ROOT / "outputs/unseen_chr20_22/summary_probe_prior.csv"); v = v[np.isclose(v.mask_fraction, FRACTION)]
        v = v[["arm", "seed", "prior", "mac_pcc", "skill_vs_global_prior", "mae", "mse", "skill_vs_own_prior"]].add_prefix("val_").rename(
            columns={"val_arm": "arm", "val_seed": "seed", "val_prior": "prior"})
        df.merge(v, on=["arm", "seed", "prior"], how="left").to_csv(out / "summary_test_vs_validation.csv", index=False)


if __name__ == "__main__":
    main()
