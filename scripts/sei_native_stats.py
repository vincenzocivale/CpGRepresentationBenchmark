#!/usr/bin/env python3
"""Native dim + effective non-constant dims of the raw Sei stores (streamed; no SVD/PCA). Writes outputs/representation_audit/sei_native_stats.json."""
import json
import h5py
import numpy as np

out = {}
for name in ("sei_latent_native", "sei_functional_native"):
    with h5py.File(f"data/cache/representations/{name}.h5") as h:
        E = h["embedding"]; n, d = E.shape
        s1 = np.zeros(d); s2 = np.zeros(d); mx = np.full(d, -np.inf); mn = np.full(d, np.inf)
        for i in range(0, n, 8192):
            x = E[i:i + 8192].astype(np.float64)
            s1 += x.sum(0); s2 += (x ** 2).sum(0); mx = np.maximum(mx, x.max(0)); mn = np.minimum(mn, x.min(0))
        var = s2 / n - (s1 / n) ** 2
        out[name] = {"n_loci": int(n), "native_dim": int(d), "dtype": str(E.dtype), "n_dims_max_gt_min": int((mx > mn).sum()),
                     "n_dims_var_gt_1e-8": int((var > 1e-8).sum()), "n_all_zero_dims": int(((mx == 0) & (mn == 0)).sum()),
                     "participation_ratio_of_dim_variance": float(var.sum() ** 2 / (var ** 2).sum())}
json.dump(out, open("outputs/representation_audit/sei_native_stats.json", "w"), indent=2)
print(json.dumps(out, indent=2))
