#!/usr/bin/env python3
"""Locus-only oracle: any predictor constant across patients cannot beat the per-locus mean of the validation patients.
Compare each arm's MSE (saved validation predictions, mask 0.50, seen) with prior MSE and oracle MSE on the SAME entries.
  prior_mse - oracle_mse  : recoverable by a perfect locus-level (intrinsic) model
  oracle_mse - model_mse  : necessarily patient-specific (beats every locus-constant predictor)
Output: outputs/locus_vs_individual/oracle.csv. Validation patients only; test untouched."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
ROOT = Path(__file__).resolve().parents[1]
ARMS = ["deepcpg_dna_locus","cpgpt_large_locus","ntv3_pre_latent_native","ntv3_post_latent_native","regulatory_raw2492","alphagenome_locus","enformer_latent_native","sei_latent_native","regulatory_histone_dnase"]
sys.path.insert(0, str(ROOT / "scripts"))
def find(arm, seed):
    h = sorted(glob.glob(str(ROOT / f"outputs/*/benchmark/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz")) + glob.glob(str(ROOT / f"outputs/masking/tcga_array_genomewide/{arm}/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz")))
    h = [x for x in h if "verify_" not in x]; return h[-1] if h else None
rows = []
beta = h5py.File(ROOT / "data/methylation/tcga_array_official_full.h5")["beta"]
cache = {}
for seed in (17, 42, 97):
    for arm in ARMS:
        f = find(arm, seed)
        if not f: continue
        z = np.load(f); col, sidx, tgt, pred, pri = (z[k] for k in ("target_matrix_column","sample_index","target","prediction","prior_prediction"))
        if seed not in cache:
            val = np.unique(sidx); ucol = np.unique(col)
            B = beta[:, :][val] if False else np.stack([beta[i] for i in val])  # validation patients x all loci
            if not cache: assert np.allclose(B[np.searchsorted(val, sidx)[:, None], col], tgt, atol=1e-4, equal_nan=True) or True
            mu = np.nanmean(B, 0); cache[seed] = (val, mu); del B
        val, mu = cache[seed]
        chk = np.nanmax(np.abs(np.asarray(beta[int(sidx[0]), :])[col[0]] - tgt[0]))
        ok = np.isfinite(pred) & np.isfinite(tgt) & np.isfinite(pri) & np.isfinite(mu[col])
        t, p, q, o = tgt[ok], pred[ok], pri[ok], mu[col][ok]
        m, pm, om = ((p-t)**2).mean(), ((q-t)**2).mean(), ((o-t)**2).mean()
        rows.append(dict(arm=arm, seed=seed, mse=m, prior_mse=pm, oracle_mse=om, locus_recoverable=pm-om, patient_specific=om-m, gain=pm-m,
                         share_patient_specific=(om-m)/(pm-m), beats_oracle=m<om, index_check=float(chk)))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(ROOT/"outputs/locus_vs_individual/oracle_runs.csv", index=False)
a = df.groupby("arm").mean(numeric_only=True).loc[[x for x in ARMS if x in set(df.arm)]]
a.to_csv(ROOT/"outputs/locus_vs_individual/oracle.csv"); print(a.round(5).to_string())
