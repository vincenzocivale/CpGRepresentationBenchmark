#!/usr/bin/env python3
"""R47: test tables for the k-mer composition reader (1 seed, 17), in the layout of the Caduceus tables (r36_caduceus_test_tables.py). Read-only on the saved TEST outputs.

Writes outputs/paper_kmer_test_v1/:
  table1_row_kmer.csv   Table 1 row (mask 0.50: MSE, MAE, MAS-PCC, MAC-PCC = within-CpG r, skill vs per-CpG training mean) + mask sweep rows in the same csv (all 5 masks)
  per_sample.csv        outputs/paper_error_anatomy_v1/per_sample.csv (text copied) + k-mer rows (mask 0.50, same formulas as error_anatomy.py; code first checked on Enformer)
  error_by_type.csv     per TCGA tumour type (GDC label, >= 10 test samples): skill of k-mer, the four S2F arms, S2F mean - k-mer (paired bootstrap, 1,000 draws, same seed as Caduceus)
The R18 type-prior skill comes from scripts/hal/r18_within_type_gain.py --extra-arms kmer_composition (state_info_cohort.py reads the k-mer manifest).
  python scripts/hal/r47_kmer_test_tables.py [--selfcheck]   # --selfcheck: no test read; checks the per-sample code on Enformer (test predictions of the 8 arms already public) and the manifest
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
OUT = R / "outputs/paper_kmer_test_v1"
ARM = "kmer_composition"
S2F = ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native"]
def per_sample_rows(arm, rds):
    Z = [E.load(d, "0.50") for d in rds]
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
chk = pd.DataFrame(per_sample_rows("enformer_latent_native", [rds[("enformer_latent_native", s)] for s in E.SEEDS]))
ref = ps[(ps.arm == "enformer_latent_native") & (ps["mask"] == "0.50")].reset_index(drop=True)
pd.testing.assert_frame_equal(chk[ref.columns], ref, check_exact=False, rtol=1e-9)   # same code reproduces the stored rows
print("per-sample code reproduces the stored Enformer rows")
if "--selfcheck" in sys.argv:
    sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)
man = json.loads((R / "configs/experiments/test_kmer_v1/freeze_manifest.json").read_text())
assert man["freeze_state"] == "final" and list(man["runs"]) == [f"{ARM}__seed17"], "k-mer freeze must be final with the one seed-17 run"
rd = R / man["runs"][f"{ARM}__seed17"]["run_dir"]



# 1. Table 1 row + sweep (seed 17, one run: no SD)
rows = []
for m in ["0.15", "0.30", "0.50", "0.70", "0.90"]:
    j = json.loads((rd / f"evaluation/test/seen/mask_{m}/metrics.json").read_text())
    assert j["patient_view"] == "test"
    rows.append({"arm": ARM, "label": "k-mer composition", "dim": 1370, "mask": float(m), "n_seeds": 1, **{k: j[k] for k in ["mse", "mae", "mas_pcc", "mac_pcc", "prior_mse", "skill_vs_prior", "n_pairs"]}})
pd.DataFrame(rows).to_csv(OUT / "table1_row_kmer.csv", index=False)

# 2. per-sample (mask 0.50)
km = pd.DataFrame(per_sample_rows(ARM, [rd]))
txt = (R / "outputs/paper_error_anatomy_v1/per_sample.csv").read_text()   # raw text kept: pandas parsing is not bit-exact
assert txt.endswith("\n")
(OUT / "per_sample.csv").write_text(txt + "".join(f"{r.mask},{r.arm},{r.sample_index},{r.n},{r.mse!r},{r.mse_ref!r},{r.skill!r}\n" for r in km.itertuples()))

# 3. per tumour type
meta = pd.read_csv(R / "outputs/encode_atlas_v1/sample_metadata_gdc.csv", keep_default_na=False)
lab = {int(i): ("NA" if p.startswith("TARGET") else p) for i, p in zip(meta.sample_index, meta.project_gdc)}
a50 = pd.concat([ps[ps["mask"] == "0.50"], km]).set_index(["arm", "sample_index"])
samples = sorted(km.sample_index)
sk = lambda a, ss: 1 - sum(a50.loc[(a, s), "mse"] * a50.loc[(a, s), "n"] for s in ss) / sum(a50.loc[(a, s), "mse_ref"] * a50.loc[(a, s), "n"] for s in ss)
rng, out = random.Random(20261019), []
for ct in sorted({lab[s] for s in samples} - {"NA"}):
    ss = [s for s in samples if lab[s] == ct]
    if len(ss) < 10:
        continue
    d = lambda q: np.mean([sk(a, q) for a in S2F]) - sk(ARM, q)
    bs = sorted(d([rng.choice(ss) for _ in ss]) for _ in range(1000))
    r = {"cancer": ct.replace("TCGA-", ""), "n": len(ss), "kmer": sk(ARM, ss), **{a: sk(a, ss) for a in S2F}, "delta_S2F_kmer": d(ss), "delta_lo": bs[24], "delta_hi": bs[974]}
    r["kmer_below_every_S2F"] = bool(all(r[a] > r["kmer"] for a in S2F))
    out.append(r)
t = pd.DataFrame(out); t.to_csv(OUT / "error_by_type.csv", index=False)
print(t.round(3).to_string()); print("types", len(t), "k-mer below every S2F arm in", int(t.kmer_below_every_S2F.sum()))
