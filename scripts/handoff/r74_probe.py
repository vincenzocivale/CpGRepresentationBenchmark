"""R74: composition linear probe for mean beta, SD and RT (R25 definition) + pair AUROC (R27 all pairs, closest 10%, R59) for a design variant.
Env R74_VARIANT=a|b|c (r74_design). Writes outputs/handoff_t2/r74/<variant>/{results.csv,oof.npz}. Variant a must reproduce r55/r25_c1370 composition (0.612305)."""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import r74_design as D
import state_info_common as S
import r50_matching_stringency as R50

V = D.VARIANT; out = S.ROOT / f"outputs/handoff_t2/r74/{V}"; out.mkdir(parents=True, exist_ok=True)
U = S.universe(); C = np.load(S.OUT / "r31/composition_k5_n408399.npy"); assert C.shape == (len(U), 1370)
valid, fold, chrom = U.valid.to_numpy(), U.fold.to_numpy(), U.chrom.to_numpy()
Y = U[["mean", "sd", "rt"]].to_numpy(np.float64); cache = out / "cache"; cache.mkdir(exist_ok=True)
oof = np.full((valid.sum(), 3), np.nan)
for f in range(5):
    Cf = S.comp_design(C, U, f, 512, 60000, cache); tr = np.flatnonzero(fold != f)
    mu, sd = Cf[tr].mean(0), Cf[tr].std(0); sd[sd == 0] = 1; Cs = ((Cf - mu) / sd).astype(np.float32)  # as r25_beyond_composition.run_arm
    te, o, best = S.ridge_fold(Cs[valid], Y[valid], fold[valid], f); oof[te] = o
    print(f"variant {V} step {f + 1}/5 alphas {best}", flush=True)
np.savez(out / "oof.npz", cpg_idx=U.cpg_idx.to_numpy()[valid], oof=oof)
bb = S.boot(); rows = []
for t, n in enumerate(("mean_beta", "sd_beta", "rt")):
    p, lo, hi, _ = S.r2_ci(bb, Y[valid][:, t], oof[:, t], chrom[valid]); rows.append(dict(variant=V, analysis="R25 probe", target=n, metric="r2", value=p, ci_lo=lo, ci_hi=hi, n=int(valid.sum())))
s = np.full(len(U), np.nan); s[valid] = oof[:, 1]
h, l, d = R50.match_with_distance(U, C); assert len(h) == 43787
order = np.argsort(d, kind="stable")
def pair(hh, ll):
    con = (s[hh] > s[ll]) + 0.5 * (s[hh] == s[ll]); v, lo, hi, _ = S.stat_ci(bb, chrom[hh], lambda w: S.weighted_mean(con, w)); return v, lo, hi, len(hh)
for fr in (1.0, 0.5, 0.25, 0.1):
    k = order[:int(round(fr * len(d)))]; v, lo, hi, n = pair(h[k], l[k]); rows.append(dict(variant=V, analysis="R27 pairs", target=f"closest {fr:.0%}", metric="pair_auroc", value=v, ci_lo=lo, ci_hi=hi, n=n))
p59 = Path(os.environ.get("R59_PAIRS", "/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark-fig2/outputs/fig2_r59_r61/r59/pairs.csv"))
q = pd.read_csv(p59); ids = U.cpg_idx.to_numpy(); hh, ll = np.searchsorted(ids, q.cpg_var.to_numpy()), np.searchsorted(ids, q.cpg_stable.to_numpy())
assert (ids[hh] == q.cpg_var.to_numpy()).all() and (ids[ll] == q.cpg_stable.to_numpy()).all()
v, lo, hi, n = pair(hh, ll); rows.append(dict(variant=V, analysis="R59 pairs", target="mean-matched", metric="pair_auroc", value=v, ci_lo=lo, ci_hi=hi, n=n))
pd.DataFrame(rows).to_csv(out / "results.csv", index=False); print(pd.DataFrame(rows).round(4).to_string())
