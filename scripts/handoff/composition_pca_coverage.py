"""Audit (T2): how much of the 1,370 composition features does the per-fold PCA-512 used in the c1370 probes retain?
Reads the cached fold-0..4 PCA (outputs/paper_state_info_v1/r25_c1370/pca_composition_c1370_d512_n60000_N408399_f*.npz) and the 1,370-column matrix
(outputs/paper_state_info_v1/r31/composition_k5_n408399.npy); 60,000 random rows (seed 0) of the whole universe. CPU only, no labels, nothing written to existing folders.
Reports (a) share of total RAW variance in the 512 PCs, (b) share of the total variance of the per-column z-scored features (what the evaluation network sees) in the
same subspace, (c) minimum per-feature R2 of the subspace.  Output: outputs/handoff_t2/composition_pca_coverage.json
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); P = R / "outputs/paper_state_info_v1"
C = np.load(P / "r31/composition_k5_n408399.npy", mmap_mode="r")
rows = np.sort(np.random.default_rng(0).choice(C.shape[0], 60000, replace=False))
X = np.asarray(C[rows], np.float64); Xc = X - X.mean(0); sd = Xc.std(0)
res = {"n_rows": len(rows), "n_features": X.shape[1], "min_column_sd": float(sd.min()), "n_columns_sd_lt_1e-3": int((sd < 1e-3).sum())}
Z = Xc / sd
for f in range(5):
    z = np.load(P / f"r25_c1370/pca_composition_c1370_d512_n60000_N408399_f{f}.npz"); V = z["V"].astype(np.float64)
    raw = (Xc @ V); std = ((Xc) @ V)  # raw PCs (what the probe receives, before per-PC standardisation)
    shr = (raw ** 2).sum() / (Xc ** 2).sum()
    # std-space: project the z-scored features on the same directions (V is orthonormal in raw space, not in z-space): use the least-squares reconstruction of Z from the PC scores
    S = raw; B = np.linalg.lstsq(S, Z, rcond=None)[0]; r2 = 1 - ((Z - S @ B) ** 2).sum(0) / (Z ** 2).sum(0)
    res[f"fold{f}"] = dict(raw_variance_share=float(shr), zscored_variance_share_lstsq=float(1 - ((Z - S @ B) ** 2).sum() / (Z ** 2).sum()),
                           min_feature_r2=float(r2.min()), median_feature_r2=float(np.median(r2)), n_features_r2_lt_0_5=int((r2 < .5).sum()))
out = R / "outputs/handoff_t2"; out.mkdir(exist_ok=True); (out / "composition_pca_coverage.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
