#!/usr/bin/env python3
"""T2 handoff: CPTAC-3 EPIC-only CpGs, six prior x network configurations for every arm and seed, from the SAVED reader deltas (CPU, no network run, no TCGA test read).

Configurations: global_alone | global_network | predicted_alone | predicted_network | measured_alone | measured_network
  prior = sigmoid(logit); network = sigmoid(prior_logit + delta) (delta saved by r45_cptac_eval.py infer / r58_cptac_v2.py infer; never sees the prior).
  global = TCGA-train global mean beta; predicted = ridge probe (probe_<arm>.npz, key probe_logit); measured = CPTAC prior-half mean of each CpG (oracle_logit).
Metrics per config: mse, mae, skill_vs_global_mean (1 - mse / mse of global_alone), mac_pcc (mean over CpGs of per-CpG r over samples; undefined = NaN for the *_alone
configs because their prediction is constant over samples), r_cpg_mean (Pearson across CpGs of the per-CpG predicted mean vs the per-CpG mean measured on the eval samples).
CI (mse, mae, skill): same paired bootstrap as r45_cptac_eval.py analyze (samples x 1-Mb blocks, 2,000 replicates, seed 17, gse90496_contrasts.weights).
Self-check: network mse of every (arm, seed) must equal the stored results_per_seed*.csv (<1e-9) before anything is written.
Usage: cptac_six_configs.py <main_repo_root> <out_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts/hal"))
import gse90496_contrasts as GC  # noqa: E402  (weights only)
SRC = ROOT / "outputs/paper_r58_cptac_v1"
sig = lambda z: 1 / (1 + np.exp(-z))
TISSUE = {"Bronchus and lung": "Lung", "Kidney": "Kidney", "Uterus, NOS": "Uterus", "Brain": "Brain", "Skin": "Skin", "Pancreas": "Pancreas"}  # r45_cptac_eval.py:TISSUE, others -> Head and neck

z = np.load(ROOT / "outputs/paper_r45_cptac_v1/cptac_common.npz")
loci = pd.read_parquet(ROOT / "data/derived/r45_cptac/loci.parquet"); samples = pd.read_csv(ROOT / "data/derived/r45_cptac/samples.tsv", sep="\t")
ns = int((loci.role == "shared").sum()); tgt = loci.iloc[ns:].reset_index(drop=True)
assert np.array_equal(tgt.cpg_idx.to_numpy(), z["target_cpg_idx"])
eh = z["eval_rows"]; grp = samples.tissue.map(TISSUE).fillna("Head and neck").to_numpy()[eh]
blk = (tgt.chr.astype(str) + ":" + (tgt.pos // 1_000_000).astype(str)).to_numpy(); order = np.argsort(blk, kind="stable"); bs = blk[order]
starts = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]]); Bn = len(starts); P = len(eh)
T = z["target_beta"][:, order]; fin = np.isfinite(T)
cell = lambda m: np.add.reduceat(np.where(fin, m, 0.0), starts, axis=1)
Ncell = cell(np.ones_like(T)); pw, bw = GC.weights(P, Bn, 2000, 17); boot = lambda c: np.sum((pw @ c) * bw, 1); nb = boot(Ncell); Nt = Ncell.sum()
gl = np.full(T.shape[1], float(z["global_logit"])); orc = z["oracle_logit"][order]; orc = np.where(np.isfinite(orc), orc, gl)
mean_eval = np.nanmean(T, 0)

def mac(pred, mk=None):
    t = T if mk is None else T[mk]; p = pred if mk is None else pred[mk]; ok = np.isfinite(t); n = ok.sum(0)
    pp, tt = np.where(ok, p, 0.0), np.where(ok, t, 0.0); mp, mt = pp.sum(0) / np.maximum(n, 1), tt.sum(0) / np.maximum(n, 1)
    dp, dt = np.where(ok, p - mp, 0), np.where(ok, t - mt, 0); den = np.sqrt((dp ** 2).sum(0) * (dt ** 2).sum(0))
    r = np.where((n >= 2) & (den > 0), (dp * dt).sum(0) / np.where(den > 0, den, 1), np.nan)
    return float(np.nanmean(r))

def rcpg(pred, mk=None):
    t = T if mk is None else T[mk]; p = np.where(np.isfinite(t), pred if mk is None else pred[mk], np.nan)
    a, b = np.nanmean(p, 0), np.nanmean(t, 0); ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

LAB = {"ntv3_v2_pre": "NTv3-pre 2026", "ntv3_v2_post": "NTv3-post 2026"}
arms = sorted(p.name for p in (SRC / "infer").iterdir())
stored = pd.read_csv(SRC / "results_per_seed.csv"); stored_old = pd.read_csv(ROOT / "outputs/paper_r45_cptac_v1/results_per_seed.csv")
rows, trows = [], []; seeds_by_arm = {}
glob_c = cell((sig(gl)[None] - T) ** 2); glob_mse = glob_c.sum() / Nt; glob_b = boot(glob_c) / nb
def emit(arm, seed, cfg, c_se, c_ae, pred, comp_net, tag):
    m, a = c_se.sum() / Nt, c_ae.sum() / Nt; mb, ab = boot(c_se) / nb, boot(c_ae) / nb
    sk = 1 - m / glob_mse; skb = 1 - mb / glob_b
    d = dict(arm=arm, seed=seed, config=cfg, mse=m, mse_lo=np.quantile(mb, .025), mse_hi=np.quantile(mb, .975), mae=a, mae_lo=np.quantile(ab, .025), mae_hi=np.quantile(ab, .975),
             skill=sk, skill_lo=np.quantile(skb, .025), skill_hi=np.quantile(skb, .975), mac_pcc=mac(pred) if comp_net else np.nan, r_cpg_mean=rcpg(pred))
    rows.append(d); return d
for arm in arms:
    pl = np.load(SRC / f"probe_{arm}.npz")["probe_logit"][order]
    ss = sorted(int(f.stem.split("_")[1]) for f in (SRC / "infer" / arm).glob("seed_*.npz")); seeds_by_arm[arm] = ss
    pri = {"global": gl, "predicted": pl, "measured": orc}
    for name, pr in pri.items():  # prior alone (seed-independent): one row with seed = 'all'
        p = np.broadcast_to(sig(pr)[None], T.shape).copy(); emit(arm, "all", f"{name}_alone", cell((p - T) ** 2), cell(np.abs(p - T)), p, False, "")
    for s in ss:
        d = np.load(SRC / "infer" / arm / f"seed_{s}.npz")["delta"][:, order]
        for name, pr in pri.items():
            p = sig(pr[None] + d); r = emit(arm, s, f"{name}_network", cell((p - T) ** 2), cell(np.abs(p - T)), p, True, "")
            key = {"global": "global", "predicted": "probe", "measured": "oracle"}[name]
            ref = stored[(stored.arm == arm) & (stored.seed == s) & (stored.prior == key)]
            if not len(ref): ref = stored_old[(stored_old.arm == arm) & (stored_old.seed == s) & (stored_old.prior == key)]
            assert len(ref) == 1 and abs(ref.mse.iloc[0] - r["mse"]) < 1e-9 and abs(ref.mac_pcc.iloc[0] - r["mac_pcc"]) < 1e-9, (arm, s, key, ref.mse.values, r["mse"])
            if name == "predicted":  # tissue breakdown: all six configs
                pass
        for name, pr in pri.items():
            p = sig(pr[None] + d)
            for t in sorted(set(grp)):
                mk = grp == t; nt = Ncell[mk].sum()
                trows.append(dict(arm=arm, seed=s, tissue=t, config=f"{name}_network", n_samples=int(mk.sum()), mse=cell((p - T) ** 2)[mk].sum() / nt, mae=cell(np.abs(p - T))[mk].sum() / nt,
                                  mac_pcc=mac(p, mk), r_cpg_mean=rcpg(p, mk), mse_global_alone=glob_c[mk].sum() / nt))
    for name, pr in pri.items():
        p = np.broadcast_to(sig(pr)[None], T.shape)
        for t in sorted(set(grp)):
            mk = grp == t; nt = Ncell[mk].sum()
            trows.append(dict(arm=arm, seed="all", tissue=t, config=f"{name}_alone", n_samples=int(mk.sum()), mse=cell((p - T) ** 2)[mk].sum() / nt, mae=cell(np.abs(p - T))[mk].sum() / nt,
                              mac_pcc=np.nan, r_cpg_mean=rcpg(p, mk), mse_global_alone=glob_c[mk].sum() / nt))
    print(arm, "seeds", ss, "ok", flush=True)
R = pd.DataFrame(rows); R["n_samples"] = P; R["n_cpgs"] = T.shape[1]; R["n_entries"] = int(Nt)
Tt = pd.DataFrame(trows); Tt["skill"] = 1 - Tt.mse / Tt.mse_global_alone
R.to_csv(OUT / "cptac_six_configs_per_seed.csv", index=False); Tt.to_csv(OUT / "cptac_six_configs_by_tissue_per_seed.csv", index=False)
json.dump({"seeds_by_arm": seeds_by_arm, "n_eval_samples": P, "n_targets": int(T.shape[1]), "n_blocks": Bn, "n_entries": int(Nt), "mse_global_alone": float(glob_mse)}, open(OUT / "cptac_six_configs_meta.json", "w"), indent=1)
print("done", len(R), len(Tt))
