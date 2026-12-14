#!/usr/bin/env python3
"""R55: test tables for the two NTv3 v2 reader runs (ntv3_v2_pre, ntv3_v2_post, seed 17), clone of r36_caduceus_test_tables.py. Read-only on the saved TEST outputs.

Writes outputs/paper_ntv3v2_test_v1/ (v1 files are never touched):
  metrics_all_masks_test.csv   outputs/test_confirmation_v2/analysis/metrics_all_masks_test.csv + v2 rows (existing rows copied unchanged)
  summary_mask050_test_ntv3v2.csv, mask_sweep_seedmean_test_ntv3v2.csv   v2 rows only, same pandas code as analyze_test_confirmation_v2.py (existing arms asserted identical)
  per_sample.csv               outputs/paper_error_anatomy_v1/per_sample.csv (text copied) + v2 rows (mask 0.50, one seed, same formulas as error_anatomy.py; code first checked on Enformer)
  paired_delta_mse_test_ntv3v2.csv   NTv3-post v2 vs NTv3-pre v2 (delta MSE = post - pre, 2,000 patient x 1-Mb-block bootstrap, RNG 17, as the v1 P2 rows);
                                     also the v1 pair on seed 17 recomputed with the same code (asserted equal to the stored v1 P2 seed-17 row)
  error_by_type.csv            per TCGA tumour type (GDC label, >= 10 test samples): skill of NTv3-pre/post v2 and v1, post - pre (paired bootstrap, v2 and v1)
No table1_seed_sd: it needs the 3-seed spread; the v2 arms have one seed.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import state_info_common as S
import r58_ms  # R58 multi-seed: R58_MS=1 reads seeds 17/42/97 of the 2026 readers and writes outputs/paper_ntv3v2_test_v1_ms

sys.path.insert(0, str(S.ROOT / "scripts"))
import analyze_test_confirmation_v2 as A  # noqa: E402
import error_anatomy_genomic as E  # noqa: E402

R = S.ROOT
OUT = r58_ms.sfx(R / "outputs/paper_ntv3v2_test_v1")
ANA = R / "outputs/test_confirmation_v2/analysis"
PRE, POST = "ntv3_v2_pre", "ntv3_v2_post"
V2 = [PRE, POST]
M5 = ["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]
runs = r58_ms.v2_runs(R)   # (arm, seed) -> run dir
assert sorted(runs) == sorted((a, s) for a in V2 for s in r58_ms.SEEDS)
runs17 = {a: d for (a, s), d in runs.items() if s == 17}
OUT.mkdir(parents=True, exist_ok=True)

# 1. metrics, summary, sweep
old = pd.read_csv(ANA / "metrics_all_masks_test.csv")
rows = []
for (arm, seed), d in runs.items():
    for m in A.MASKS:
        j = json.loads((d / f"evaluation/test/seen/mask_{m}/metrics.json").read_text())
        assert j["patient_view"] == "test"
        rows.append({"arm": arm, "seed": seed, "mask": float(m), **{k: j[k] for k in ["mse", "mae", "mas_pcc", "mac_pcc", "prior_mse", "skill_vs_prior", "n_pairs"]}})
met = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
met.to_csv(OUT / "metrics_all_masks_test.csv", index=False)
summ = met[met["mask"] == 0.5].groupby("arm").agg(**{f"{k}_mean": (k, "mean") for k in M5}, mse_min=("mse", "min"), mse_max=("mse", "max"))
summ = summ[[f"{k}_mean" for k in M5] + ["mse_min", "mse_max"]]
sweep = met.groupby(["arm", "mask"])[M5].mean().reset_index()
for new, f, key in ((summ.reset_index(), "summary_mask050_test.csv", "arm"), (sweep, "mask_sweep_seedmean_test.csv", ["arm", "mask"])):
    o = pd.read_csv(ANA / f)
    n = new[~new["arm"].isin(V2)].set_index(key).loc[o.set_index(key).index].reset_index()
    pd.testing.assert_frame_equal(n[o.columns], o, check_exact=False, rtol=1e-12)   # existing arms reproduce
    new[new["arm"].isin(V2)][o.columns].to_csv(OUT / f.replace(".csv", "_ntv3v2.csv"), index=False)

# 2. per-sample (mask 0.50)
def per_sample_rows(arm, rd_by_seed):
    Z = [E.load(rd_by_seed[s], "0.50") for s in rd_by_seed]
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
new = pd.concat([pd.DataFrame(per_sample_rows(a, {s: runs[(a, s)] for s in r58_ms.SEEDS})) for a in V2])
txt = (R / "outputs/paper_error_anatomy_v1/per_sample.csv").read_text()   # raw text kept: pandas parsing is not bit-exact
assert txt.endswith("\n")
(OUT / "per_sample.csv").write_text(txt + "".join(f"{r.mask},{r.arm},{r.sample_index},{r.n},{r.mse!r},{r.mse_ref!r},{r.skill!r}\n" for r in new.itertuples()))

if not r58_ms.MS:   # multi-seed: per-seed rows and the seed mean come from r58_test_contrasts.py
    # 3. paired contrast post vs pre (delta MSE = post - pre), v2 and v1 (seed 17), same code and bootstrap as the v1 P2 rows
    from cpg_repr_benchmark.data.methylation import read_axis  # noqa: E402
    from cpg_repr_benchmark.encode_atlas.statistics import prediction_table  # noqa: E402
    cfg0 = yaml.safe_load((runs17[PRE] / "resolved_config.yaml").read_text())
    _, names = read_axis(R / cfg0["dataset"]["methylation_h5"])
    registry = pd.read_parquet(R / "outputs/encode_atlas_v1/loci.parquet")
    def tab(rd):
        with np.load(rd / "evaluation/test/seen/mask_0.50/predictions.npz") as h:
            return prediction_table({x: h[x] for x in h.files}, registry, names)
    res = []
    for label, ref_rd, alt_rd, a_name, r_name in (("v2", runs17[PRE], runs17[POST], POST, PRE),
                                                  ("v1", rds[(A.NTV3_PRE, 17)], rds[(A.NTV3_POST, 17)], A.NTV3_POST, A.NTV3_PRE)):
        c = A.cells(tab(ref_rd), tab(alt_rd))
        pt, base, est = A.boot_cells(c, 2000, 17)
        ci, p = A.ci_p(pt, est)
        res.append({"version": label, "arm": a_name, "reference": r_name, "seed": 17, "delta_mse": pt, "rel_delta_mse": pt / base, "ci_lo": ci[0], "ci_hi": ci[1],
                    "p_boot": p, "n_pairs": c["n_pairs"], "n_obs": c["n_obs"]})
    pv = pd.read_csv(ANA / "paired_delta_mse_test.csv")
    r1 = pv[(pv.arm == A.NTV3_POST) & (pv.reference == A.NTV3_PRE) & (pv.seed.astype(str) == "17")].iloc[0]
    assert np.isclose(res[1]["delta_mse"], r1.delta_mse, rtol=1e-9) and np.isclose(res[1]["ci_lo"], r1.ci_lo, rtol=1e-9), "v1 P2 seed-17 row not reproduced"
    pd.DataFrame(res).to_csv(OUT / "paired_delta_mse_test_ntv3v2.csv", index=False)
    print(pd.DataFrame(res).round(5).to_string())


# 4. per tumour type
meta = pd.read_csv(R / "outputs/encode_atlas_v1/sample_metadata_gdc.csv", keep_default_na=False)
lab = {int(i): ("NA" if p.startswith("TARGET") else p) for i, p in zip(meta.sample_index, meta.project_gdc)}
a50 = pd.concat([ps[ps["mask"] == "0.50"], new]).set_index(["arm", "sample_index"])
samples = sorted(new.sample_index.unique())
sk = lambda a, ss: 1 - sum(a50.loc[(a, s), "mse"] * a50.loc[(a, s), "n"] for s in ss) / sum(a50.loc[(a, s), "mse_ref"] * a50.loc[(a, s), "n"] for s in ss)
rng, out = random.Random(20261019), []
for ct in sorted({lab[s] for s in samples} - {"NA"}):
    ss = [s for s in samples if lab[s] == ct]
    if len(ss) < 10:
        continue
    d2 = lambda q: sk(POST, q) - sk(PRE, q)
    d1 = lambda q: sk(A.NTV3_POST, q) - sk(A.NTV3_PRE, q)
    draws = [[rng.choice(ss) for _ in ss] for _ in range(1000)]
    b2, b1 = (sorted(f(q) for q in draws) for f in (d2, d1))
    out.append({"cancer": ct.replace("TCGA-", ""), "n": len(ss), "NTv3-pre_v2": sk(PRE, ss), "NTv3-post_v2": sk(POST, ss), "post_minus_pre_v2": d2(ss),
                "v2_lo": b2[24], "v2_hi": b2[974], "NTv3-pre_v1": sk(A.NTV3_PRE, ss), "NTv3-post_v1": sk(A.NTV3_POST, ss), "post_minus_pre_v1": d1(ss),
                "v1_lo": b1[24], "v1_hi": b1[974]})
t = pd.DataFrame(out); t.to_csv(OUT / "error_by_type.csv", index=False)
print(t.round(3).to_string()); print("types", len(t))

if r58_ms.MS:   # Table 1 with the seed SD of the 2026 arms (rows of the 2025 arms are in the same folder, as in test_confirmation_v2/analysis)
    import subprocess
    subprocess.run([sys.executable, str(R / "scripts/make_table1_seed_sd.py"), str(OUT)], check=True, stdout=subprocess.DEVNULL, cwd=R)
    t1 = pd.read_csv(OUT / "table1_seed_sd.csv"); t1[t1.arm.isin(V2)].to_csv(OUT / "table1_seed_sd_ntv3v2.csv", index=False); print(t1[t1.arm.isin(V2)].round(5).to_string())
