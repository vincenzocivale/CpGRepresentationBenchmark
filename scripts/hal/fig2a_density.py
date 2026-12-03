#!/usr/bin/env python3
"""Fig. 2a export: per arm, 2D histogram (50x50 on [0,1]^2) of measured mean beta (x) vs out-of-fold probe prediction (y, clipped).
Arms: every r25/oof_<arm>.npz (column 0 = mean beta) + `trees` (r31 outer-fold boosted-tree predictions, rebuilt from the cached trees/t0_f{f}_g{f}.npy).
Read-only on existing outputs. Writes outputs/paper_state_info_v1/fig2a_density/{density,summary,mean_sd_density,mean_sd_meta}.csv.
  python scripts/hal/fig2a_density.py
"""
import numpy as np
import pandas as pd

import state_info_common as S

B = 50
U = S.universe(False)
valid = U.valid.to_numpy()
ids, y, fold = U.cpg_idx.to_numpy()[valid], U["mean"].to_numpy()[valid], U.fold.to_numpy()[valid]
r25, r31 = S.ROOT / "outputs/paper_state_info_v1/r25", S.ROOT / "outputs/paper_state_info_v1/r31"
P = {}
for p in sorted(r25.glob("oof_*.npz")):
    d = np.load(p)
    assert (d["cpg_idx"] == ids).all(), f"{p.name}: cpg_idx not aligned with the valid universe"
    P[p.stem[4:]] = d["oof"][:, 0]
t = np.full(len(ids), np.nan)  # same row order as r31 (valid universe rows); fold-f rows come from the outer fit g == f
for f in range(5):
    a = np.load(r31 / "trees" / f"t0_f{f}_g{f}.npy"); assert len(a) == (fold == f).sum()
    t[fold == f] = a
P["trees"] = t

ref = pd.read_csv(r25 / "results.csv"); ref = ref[(ref.target == "mean_beta") & ref.variant.isin(["embedding", "composition"])].set_index("arm").value
ref["trees"] = pd.read_csv(r31 / "base_trees_composition.csv").query("target == \"mean_beta\" and variant == \"trees\"").value.iloc[0]
edges = np.linspace(0, 1, B + 1)
dens, summ = [], []
for arm, p in P.items():
    assert np.isfinite(p).all() and len(p) == len(y)
    H = np.histogram2d(y, np.clip(p, 0, 1), bins=[edges, edges])[0].astype(np.int64)
    assert H.sum() == len(y), "measured mean beta outside [0,1]"
    xb, yb = np.nonzero(H)
    dens.append(pd.DataFrame(dict(arm=arm, x_bin=xb, y_bin=yb, count=H[xb, yb])))
    summ.append(dict(arm=arm, n=len(y), r2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), pearson=np.corrcoef(y, p)[0, 1],
                     r2_results_csv=ref.get(arm, np.nan)))
od = S.ROOT / "outputs/paper_state_info_v1/fig2a_density"; od.mkdir(exist_ok=True)
pd.concat(dens).to_csv(od / "density.csv", index=False)
s = pd.DataFrame(summ); s.drop(columns="r2_results_csv").to_csv(od / "summary.csv", index=False)
print(s.to_string(index=False))

# mean-vs-SD panel: 2D histogram (60x60) of measured mean (x) and SD (y, last bin catches values above sd_max) over the same valid universe
sd = U.sd.to_numpy()[valid]; assert np.isfinite(sd).all()
sd_max = float(np.ceil(np.percentile(sd, 99.9) * 100) / 100)
H = np.histogram2d(y, np.clip(sd, 0, sd_max), bins=[np.linspace(0, 1, 61), np.linspace(0, sd_max, 61)])[0].astype(np.int64)
assert H.sum() == len(y)
xb, yb = np.nonzero(H)
pd.DataFrame(dict(x_bin=xb, y_bin=yb, count=H[xb, yb])).to_csv(od / "mean_sd_density.csv", index=False)
# R2 of mean alone -> SD and the decile edges are copied from the stored R41 outputs (baseline = GBT on mu, mu(1-mu); identical across arms)
r41 = S.ROOT / "outputs/paper_state_info_v1/r41"
rr = pd.read_csv(r41 / "results.csv"); rr = rr[(rr.target == "sd") & (rr.variant == "baseline") & (rr.metric == "r2")]
assert rr.value.nunique() == 1 and (rr.n == len(y)).all()
bv = pd.read_csv(r41 / "bins_v2.csv"); bv = bv[bv.arm == bv.arm.iloc[0]].drop_duplicates("bin").sort_values("bin")
assert len(bv) == 10
meta = dict(n=len(y), sd_max=sd_max, r2_mean_only=rr.value.iloc[0], **{f"edge_{i}": e for i, e in enumerate(list(bv.mu_lo) + [bv.mu_hi.iloc[-1]])})
pd.DataFrame([meta]).to_csv(od / "mean_sd_meta.csv", index=False)
print(pd.DataFrame([meta]).T.to_string())
