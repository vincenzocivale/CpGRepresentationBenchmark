#!/usr/bin/env python3
"""R25 beyond-composition: what does each embedding hold that sequence composition does not?

Per arm: PCA (per fold, training chromosomes) if wider than --pca-dim; ridge-regress the embedding on composition features
(training chromosomes), residual = embedding - fitted. Linear probes (frozen chromosome folds) for mean beta, between-sample SD of
beta, replication timing (ridge) and the 13 EWAS-v3 main tasks (logistic) from: composition only, embedding, residual, embedding+composition.
Outputs outputs/paper_state_info_v1/r25/{results,partition}.csv + summary.md; oof_*.npz feed R27.
  python scripts/hal/r25_beyond_composition.py [--smoke] [--arms a b] [--kmax 4] [--no-ewas]
"""
import argparse
import time

import numpy as np
import pandas as pd
import yaml

import state_info_common as S

TARGETS = ("mean_beta", "sd_beta", "rt")


def residualise(Z, Cs, tr, n_fit=100_000):
    """Z minus its ridge fit on composition Cs; fitted on <= n_fit training rows (shortcut: subsample, OLS-like lambda=1)."""
    rows = np.random.default_rng(0).choice(tr, min(n_fit, len(tr)), replace=False)
    A = np.c_[Cs[rows], np.ones(len(rows), np.float32)].astype(np.float64)
    W = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ Z[rows])
    R = (Z - np.c_[Cs, np.ones(len(Cs), np.float32)] @ W).astype(np.float32)
    assert np.abs(A.T @ R[rows]).max() <= 1e-2 * np.abs(A.T @ Z[rows]).max() + 1e-6, "residual still correlated with composition"
    return R


def ewas_tasks(U, cap):
    m = yaml.safe_load(open(S.ROOT / "configs/ewas_v3/main_trait_panel.yaml"))
    ids, fold, out = U.cpg_idx.to_numpy(), U.fold.to_numpy(), {}
    for t in m["main_tasks"]:
        d = pd.read_csv(S.ROOT / t["sets"]["primary"]["matching"]["main"]["path"])  # frozen pairs, primary threshold, main matching
        pos, bg = np.searchsorted(ids, d.positive_cpg_idx), np.searchsorted(ids, d.background_cpg_idx)
        ok = (pos < len(ids)) & (bg < len(ids))
        ok[ok] &= (ids[pos[ok]] == d.positive_cpg_idx[ok]) & (ids[bg[ok]] == d.background_cpg_idx[ok])
        d, pos, bg = d[ok], pos[ok], bg[ok]
        if len(d) > cap:  # shortcut: whole pairs subsampled (seed 17) to bound the cost of 105 logistic fits; paper uses all pairs
            k = np.sort(np.random.default_rng(17).choice(len(d), cap, replace=False)); d, pos, bg = d.iloc[k], pos[k], bg[k]
        pf = d.outer_fold.to_numpy()
        if len(d) == 0 or set(pf) != set(range(5)):
            print("skip EWAS task (a fold has no pairs):", t["task"], flush=True); continue
        assert (fold[pos] == pf).all() and (fold[bg] == pf).all(), "pair folds differ from the frozen chromosome folds"
        n = len(d)
        out[t["task"]] = dict(rows=np.r_[pos, bg], y=np.r_[np.ones(n, int), np.zeros(n, int)], fold=np.tile(pf, 2),
                              chrom=np.tile(d.chromosome.to_numpy(str), 2), n=n)
    return out


def run_arm(arm, U, C, a, od):
    """Probe scores for one arm (arm=None: composition only). Returns oof per variant and EWAS scores per (task, variant)."""
    ids, fold, valid = U.cpg_idx.to_numpy(), U.fold.to_numpy(), U.valid.to_numpy()
    Y = U[["mean", "sd", "rt"]].to_numpy(np.float64)
    store = X = None
    if arm:
        store = S.load_store(arm); X = store.load(ids)
    tasks = {} if a.no_ewas else ewas_tasks(U, a.pair_cap)
    oof, ew = {}, {}
    for f in range(5):
        tr = np.flatnonzero(fold != f)
        Cf = S.comp_design(C, U, f, a.pca_dim, a.n_fit, od)
        mu, sd = Cf[tr].mean(0), Cf[tr].std(0); sd[sd == 0] = 1
        Cs = ((Cf - mu) / sd).astype(np.float32)  # composition standardised on training chromosomes
        if arm is None:
            V = {"composition": Cs}
        else:
            Z = S.project(X, S.pca_fold(arm, store, U, f, a.pca_dim, a.n_fit, od))
            V = {"embedding": Z, "residual": residualise(Z, Cs, tr), "emb+comp": np.c_[Z, Cs]}
        for v, Xv in V.items():
            te, o, _ = S.ridge_fold(Xv[valid], Y[valid], fold[valid], f)
            oof.setdefault(v, np.full((valid.sum(), 3), np.nan))[te] = o
            for k, tk in tasks.items():
                te, s, _ = S.logit_fold(Xv[tk["rows"]], tk["y"], tk["fold"], f)
                ew.setdefault((k, v), np.full(len(tk["y"]), np.nan))[te] = s
        print(arm, f"step {f + 1}/5", flush=True)
    return oof, ew, tasks


def score(arm, U, oof, ew, tasks, comp_oof, bb):
    valid = U.valid.to_numpy(); chrom = U.chrom.to_numpy()[valid]; Y = U[["mean", "sd", "rt"]].to_numpy()[valid]
    rows, rep, point = [], {}, {}
    for v, o in oof.items():
        for t, name in enumerate(TARGETS):
            point[t, v], lo, hi, rep[t, v] = S.r2_ci(bb, Y[:, t], o[:, t], chrom)
            rows.append(dict(arm=arm, target=name, variant=v, metric="r2", value=point[t, v], ci_lo=lo, ci_hi=hi, n=len(chrom)))
    for (k, v), s in ew.items():
        tk = tasks[k]; y = tk["y"].astype(bool); plan = S.RankPlan(s)
        val, lo, hi, _ = S.stat_ci(bb, tk["chrom"], lambda w: S.weighted_auroc(plan, y, w))
        rows.append(dict(arm=arm, target="ewas:" + k, variant=v, metric="auroc", value=val, ci_lo=lo, ci_hi=hi, n=tk["n"]))
    part = []
    if arm != "composition":  # variance partition of R2: unique embedding / shared / composition only
        for t, name in enumerate(TARGETS):
            c, e, ec = (S.r2_ci(bb, Y[:, t], comp_oof[:, t], chrom)[3], rep[t, "embedding"], rep[t, "emb+comp"])
            c0, e0, ec0 = point_comp(Y[:, t], comp_oof[:, t]), point[t, "embedding"], point[t, "emb+comp"]
            for lab, fn in (("unique_embedding", lambda c, e, ec: ec - c), ("shared", lambda c, e, ec: e + c - ec),
                            ("composition_only", lambda c, e, ec: ec - e)):
                d = fn(c, e, ec)
                part.append(dict(arm=arm, target=name, component=lab, value=fn(c0, e0, ec0), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
    return rows, part


def point_comp(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", nargs="*"); ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--no-ewas", action="store_true"); ap.add_argument("--pca-dim", type=int, default=512)
    ap.add_argument("--n-fit", type=int, default=60000); ap.add_argument("--pair-cap", type=int, default=5000)
    a = ap.parse_args()
    if a.smoke:
        a.pca_dim, a.n_fit, a.pair_cap, a.kmax = 32, 3000, 300, min(a.kmax, 3)
        a.arms = a.arms or ["cpgpt_large_locus", "deepcpg_dna_locus", "regulatory_histone_dnase_v1"]
    S.selfcheck()
    od = S.outdir("r25", a.smoke); U = S.universe(a.smoke)
    C = S.composition(U, a.kmax, od); S.comp_selfcheck(C, a.kmax)
    bb = S.boot(); arms = a.arms or list(S.ARMS) + list(S.ENCODE)
    print(f"universe {len(U)} CpGs, valid for continuous targets {int(U.valid.sum())}, composition {C.shape[1]} features", flush=True)
    comp_file = od / "oof_composition.npz"
    for arm in [None] + arms:
        name = arm or "composition"; fcsv = od / f"arm_{name}.csv"
        if fcsv.exists():
            continue
        t0 = time.time(); oof, ew, tasks = run_arm(arm, U, C, a, od)
        if arm is None:
            np.savez(comp_file, cpg_idx=U.cpg_idx.to_numpy()[U.valid.to_numpy()], oof=oof["composition"])
        else:
            np.savez(od / f"oof_{name}.npz", cpg_idx=U.cpg_idx.to_numpy()[U.valid.to_numpy()], oof=oof["embedding"])
        comp = np.load(comp_file)["oof"]
        rows, part = score(name, U, oof, ew, tasks, comp, bb)
        pd.DataFrame(part).to_csv(od / f"partition_{name}.csv", index=False)
        pd.DataFrame(rows).assign(seconds=time.time() - t0).to_csv(fcsv, index=False)
        print(name, "done in", round(time.time() - t0), "s", flush=True)
    R = pd.concat([pd.read_csv(f) for f in sorted(od.glob("arm_*.csv"))]); R["family"] = R.arm.map(S.FAMILY)
    P = pd.concat([pd.read_csv(f) for f in sorted(od.glob("partition_*.csv")) if f.stat().st_size > 5] or [pd.DataFrame()])
    R.to_csv(od / "results.csv", index=False); P.to_csv(od / "partition.csv", index=False)
    cont = R[R.metric == "r2"].pivot_table(index=["target", "arm"], columns="variant", values="value")
    ew = R[R.metric == "auroc"].groupby(["arm", "variant"]).value.median().unstack()
    (od / "summary.md").write_text(
        "# R25 beyond composition\n\nR2 of chromosome-held-out linear probes (pooled OOF; CIs in results.csv).\n\n```\n" + cont.round(3).to_string()
        + "\n```\n\nVariance partition (R2):\n\n```\n" + (P.pivot_table(index=["target", "arm"], columns="component", values="value").round(3).to_string() if len(P) else "n/a")
        + "\n```\n\nEWAS-v3 main tasks, median AUROC over tasks (descriptive; per task in results.csv):\n\n```\n" + (ew.round(3).to_string() if len(ew) else "n/a") + "\n```\n")
    print((od / "summary.md").read_text())


if __name__ == "__main__":
    main()
