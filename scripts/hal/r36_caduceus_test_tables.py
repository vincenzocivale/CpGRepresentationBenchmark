#!/usr/bin/env python3
"""R36: test tables for the Caduceus reader runs (3 seeds), in the layout of the 8 arms. Read-only on the saved TEST outputs.

Writes outputs/paper_caduceus_test_v1/:
  metrics_all_masks_test.csv   outputs/test_confirmation_v2/analysis/metrics_all_masks_test.csv + Caduceus rows (existing rows copied unchanged)
  summary_mask050_test_caduceus.csv, mask_sweep_seedmean_test_caduceus.csv   Caduceus rows only, same pandas code as analyze_test_confirmation_v2.py (existing arms asserted identical)
  per_sample.csv               outputs/paper_error_anatomy_v1/per_sample.csv (text copied) + Caduceus rows (mask 0.50, seed-averaged predictions, same formulas as
                               error_anatomy.py; the code is first checked on Enformer against the stored rows)
  error_by_type.csv            per TCGA tumour type (GDC label, >= 10 test samples): skill of Caduceus, the four S2F arms, S2F mean - Caduceus (paired bootstrap)
table1_seed_sd.csv is made afterwards by scripts/make_table1_seed_sd.py on this folder.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import state_info_common as S

sys.path.insert(0, str(S.ROOT / "scripts"))
import error_anatomy_genomic as E  # noqa: E402

R = S.ROOT
OUT = R / "outputs/paper_caduceus_test_v1"
ANA = R / "outputs/test_confirmation_v2/analysis"
ARM = "caduceus_ph_locus"
S2F = ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native"]
M5 = ["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]
runs = {e["seed"]: R / e["run_dir"] for e in json.loads((R / "configs/experiments/test_caduceus_v1/freeze_manifest.json").read_text())["runs"].values()}
assert sorted(runs) == [17, 42, 97]
OUT.mkdir(parents=True, exist_ok=True)

# 1. metrics, summary, sweep
old = pd.read_csv(ANA / "metrics_all_masks_test.csv")
rows = []
for s, d in sorted(runs.items()):
    for m in ["0.15", "0.30", "0.50", "0.70", "0.90"]:
        j = json.loads((d / f"evaluation/test/seen/mask_{m}/metrics.json").read_text())
        assert j["patient_view"] == "test"
        rows.append({"arm": ARM, "seed": s, "mask": float(m), **{k: j[k] for k in ["mse", "mae", "mas_pcc", "mac_pcc", "prior_mse", "skill_vs_prior", "n_pairs"]}})
met = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
met.to_csv(OUT / "metrics_all_masks_test.csv", index=False)
summ = met[met["mask"] == 0.5].groupby("arm").agg(**{f"{k}_mean": (k, "mean") for k in M5}, mse_min=("mse", "min"), mse_max=("mse", "max"))
summ = summ[[f"{k}_mean" for k in M5] + ["mse_min", "mse_max"]]
sweep = met.groupby(["arm", "mask"])[M5].mean().reset_index()
for new, f, key in ((summ.reset_index(), "summary_mask050_test.csv", "arm"), (sweep, "mask_sweep_seedmean_test.csv", ["arm", "mask"])):
    o = pd.read_csv(ANA / f)
    n = new[~new["arm"].eq(ARM)].set_index(key).loc[o.set_index(key).index].reset_index()
    pd.testing.assert_frame_equal(n[o.columns], o, check_exact=False, rtol=1e-12)   # existing arms reproduce
    new[new["arm"].eq(ARM)][o.columns].to_csv(OUT / f.replace(".csv", "_caduceus.csv"), index=False)   # Caduceus rows only (originals untouched)

# 2. per-sample (mask 0.50)
def per_sample_rows(arm, rd_by_seed):
    Z = [E.load(rd_by_seed[s], "0.50") for s in E.SEEDS]
    for z in Z[1:]:
        assert np.array_equal(z["sample_index"], Z[0]["sample_index"]) and np.array_equal(z["target_matrix_column"], Z[0]["target_matrix_column"])
    t, pr = Z[0]["target"], Z[0]["prior_prediction"]
    p = np.mean([z["prediction"] for z in Z], 0)
    ok = np.isfinite(t) & np.isfinite(pr) & np.all([np.isfinite(z["prediction"]) for z in Z], 0) & np.isfinite(p)
    nsamp = t.shape[0]; si = np.broadcast_to(np.arange(nsamp)[:, None], t.shape)[ok]
    err2, ref2 = (p[ok] - t[ok]) ** 2, (t[ok] - pr[ok]) ** 2
    se, sr, n = (np.bincount(si, w, nsamp) for w in (err2, ref2, None))
    return [{"mask": "0.50", "arm": arm, "sample_index": int(Z[0]["sample_index"][i]), "n": int(n[i]), "mse": float(se[i] / n[i]),
             "mse_ref": float(sr[i] / n[i]), "skill": float(1 - se[i] / sr[i])} for i in range(nsamp)]

ps = pd.read_csv(R / "outputs/paper_error_anatomy_v1/per_sample.csv", dtype={"mask": str})
rds = E.run_dirs(R)
chk = pd.DataFrame(per_sample_rows("enformer_latent_native", {s: rds[("enformer_latent_native", s)] for s in E.SEEDS}))
ref = ps[(ps.arm == "enformer_latent_native") & (ps["mask"] == "0.50")].reset_index(drop=True)
pd.testing.assert_frame_equal(chk[ref.columns], ref, check_exact=False, rtol=1e-9)   # same code reproduces the stored rows
cad = pd.DataFrame(per_sample_rows(ARM, runs))
txt = (R / "outputs/paper_error_anatomy_v1/per_sample.csv").read_text()   # raw text kept: pandas parsing is not bit-exact
assert txt.endswith("\n")
(OUT / "per_sample.csv").write_text(txt + "".join(f"{r.mask},{r.arm},{r.sample_index},{r.n},{r.mse!r},{r.mse_ref!r},{r.skill!r}\n" for r in cad.itertuples()))

# 3. per tumour type
meta = pd.read_csv(R / "outputs/encode_atlas_v1/sample_metadata_gdc.csv", keep_default_na=False)
lab = {int(i): ("NA" if p.startswith("TARGET") else p) for i, p in zip(meta.sample_index, meta.project_gdc)}
a50 = pd.concat([ps[ps["mask"] == "0.50"], cad]).set_index(["arm", "sample_index"])
samples = sorted(cad.sample_index)
sk = lambda a, ss: 1 - sum(a50.loc[(a, s), "mse"] * a50.loc[(a, s), "n"] for s in ss) / sum(a50.loc[(a, s), "mse_ref"] * a50.loc[(a, s), "n"] for s in ss)
rng, out = random.Random(20261019), []
for ct in sorted({lab[s] for s in samples} - {"NA"}):
    ss = [s for s in samples if lab[s] == ct]
    if len(ss) < 10:
        continue
    d = lambda q: np.mean([sk(a, q) for a in S2F]) - sk(ARM, q)
    bs = sorted(d([rng.choice(ss) for _ in ss]) for _ in range(1000))
    r = {"cancer": ct.replace("TCGA-", ""), "n": len(ss), "Caduceus": sk(ARM, ss), **{a: sk(a, ss) for a in S2F}, "delta_S2F_Caduceus": d(ss), "delta_lo": bs[24], "delta_hi": bs[974]}
    r["caduceus_below_every_S2F"] = bool(all(r[a] > r["Caduceus"] for a in S2F))
    out.append(r)
t = pd.DataFrame(out); t.to_csv(OUT / "error_by_type.csv", index=False)
print(t.round(3).to_string()); print("types", len(t), "Caduceus below every S2F arm in", int(t.caduceus_below_every_S2F.sum()))

# 4. table 1 row (make_table1_seed_sd.py on this folder, then keep the Caduceus row)
import subprocess
subprocess.run([sys.executable, str(R / "scripts/make_table1_seed_sd.py"), str(OUT)], check=True, stdout=subprocess.DEVNULL, cwd=R)
t1 = pd.read_csv(OUT / "table1_seed_sd.csv")
pd.testing.assert_frame_equal(t1[t1.arm != ARM].set_index("arm").loc[pd.read_csv(ANA / "table1_seed_sd.csv").arm].reset_index(), pd.read_csv(ANA / "table1_seed_sd.csv"), check_exact=False, rtol=1e-12)
t1[t1.arm == ARM].to_csv(OUT / "table1_seed_sd_caduceus.csv", index=False)
