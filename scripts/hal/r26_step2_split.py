#!/usr/bin/env python3
"""R26 step 2 (DESIGN, training NOT launched): split each arm's embedding into the part linearly predictable from measured ENCODE chromatin and
its orthogonal complement; save both as new benchmark stores and emit the training configs that mirror the PCA-128 controls (b1_b2 templates).

Per arm: Z = PCA-512 of the embedding (D > 512 only; fitted on the loci of the training protocol = all universe loci, as the b2 PCA-128 controls);
A = regulatory_raw2492 (binary peak tracks); Zhat = ridge(Z ~ A) (lambda by held-out-chromosome R2: fit chr1-19, validate chr20-22, then refit on all);
Zperp = Z - Zhat. Stores <arm>_enc128 / <arm>_orth128 = PCA-128 of Zhat / Zperp. Configs are the b2 PCA-128 control config of the same network with
only the representation block changed (validation view; no test authorisation). Reports the predictable fraction of embedding variance.
  python scripts/hal/r26_step2_split.py --smoke                      # tiny self-check, writes under outputs/.../smoke
  python scripts/hal/r26_step2_split.py --arm sei_latent_native      # builds the two stores (CPU, heavy for Sei) + configs
  python scripts/hal/r26_step2_split.py --configs-only               # only the config templates (stores not required)
"""
import argparse
import json

import numpy as np
import yaml

import state_info_common as S

TEMPLATE = S.ROOT / "configs/experiments/b1_b2/b2_sei_latent_native_pca128__seed17.yaml"
CFG_DIR = S.ROOT / "configs/experiments/state_split"
STORE_DIR = S.ROOT / "data/cache/representations/state_split"
LAMS = (10.0, 1e2, 1e3, 1e4, 1e5)


def emit_config(arm, part):
    name = f"s2_{arm}_{part}128"
    c = yaml.safe_load(TEMPLATE.read_text())
    c["experiment"].update(name=f"{name}__seed17", output_root="outputs/state_split/runs")
    r = c["representation"]
    r.update(name=name, store_h5=f"data/cache/representations/state_split/{name}.h5",
             source=f"PCA-128 of the {'ENCODE-predictable part' if part == 'enc' else 'ENCODE-orthogonal complement'} of {arm} (R26 step 2)")
    r["provenance"].update(role=f"R26_step2_{part}", supervision="none (linear split by measured ENCODE tracks, label-free)")
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    p = CFG_DIR / f"{name}__seed17.yaml"
    p.write_text("# TEMPLATE (R26 step 2): same imputation network as the PCA-128 controls; store is built by scripts/hal/r26_step2_split.py. Validation view only.\n"
                 + yaml.safe_dump(c, sort_keys=False))
    return p


def ridge_path(A, Z, rows, lams):
    """Centred ridge Z ~ A on `rows` for several lambdas from one eigendecomposition (A: (n, p) float32)."""
    Ar = A[rows].astype(np.float64); mA = Ar.mean(0); Ar -= mA
    mZ = Z[rows].mean(0, dtype=np.float64)
    lam, Q = np.linalg.eigh(Ar.T @ Ar); lam = np.maximum(lam, 0)
    QtB = Q.T @ (Ar.T @ (Z[rows] - mZ))
    return mA, mZ, [Q @ (QtB / (lam[:, None] + l)) for l in lams]


def split(arm, a):
    U = S.universe(a.smoke); ids, chrom = U.cpg_idx.to_numpy(), U.chrom.to_numpy()
    store = S.load_store(arm); X = store.load(ids)
    enc = S.load_store("regulatory_raw2492"); A = enc.load(ids)
    fit = np.arange(len(U))  # training protocol of the controls = all universe loci
    Z = X if X.shape[1] <= a.pca_dim else S.B.pca_transform(X, *S.B.pca_fit(X, fit[:: max(1, len(fit) // a.n_fit)], a.pca_dim)[:2])
    tr = np.flatnonzero(~np.isin(chrom, ["chr20", "chr21", "chr22"])); va = np.flatnonzero(np.isin(chrom, ["chr20", "chr21", "chr22"]))
    mA, mZ, Ws = ridge_path(A, Z, tr, LAMS)
    sst = ((Z[va] - Z[va].mean(0)) ** 2).sum()
    r2 = [1 - ((Z[va] - (A[va] - mA) @ W - mZ) ** 2).sum() / sst for W in Ws]  # held-out-chromosome R2 of A -> Z (variance-weighted over PCs)
    lam = LAMS[int(np.argmax(r2))]
    mA, mZ, (W,) = ridge_path(A, Z, fit, (lam,))
    Zhat = ((A - mA) @ W + mZ).astype(np.float32); Zperp = Z - Zhat
    Ac = A[fit].astype(np.float64) - mA
    # ridge normal equations: A'(Z - Zhat) = lambda * W exactly, so the complement is orthogonal to the ENCODE features up to the ridge shrinkage lambda
    resid_corr = Ac.T @ Zperp[fit]
    assert np.allclose(resid_corr, lam * W, rtol=1e-2, atol=1e-2 * np.abs(lam * W).max()), "split does not satisfy the ridge normal equations"
    info = dict(arm=arm, lambda_=lam, heldout_r2_by_lambda=dict(zip(map(str, LAMS), map(float, r2))), residual_to_signal_ratio=float(np.abs(resid_corr).max() / np.abs(Ac.T @ (Z[fit] - mZ)).max()), predictable_variance_fraction_fit=float(1 - (Zperp ** 2).sum() / ((Z - mZ) ** 2).sum()))
    for part, M in (("enc", Zhat), ("orth", Zperp)):
        name = f"s2_{arm}_{part}128"; dim = min(128, M.shape[1])
        emb = S.B.pca_transform(M, *S.B.pca_fit(M, fit, dim)[:2])
        meta = dict(name=name, source_arm=arm, method=f"ridge(PCA{a.pca_dim} ~ raw2492, lambda={lam}) then PCA{dim} of the {part} part", **info)
        S.B.write_store(a.store_dir / f"{name}.h5", ids, emb, meta); emit_config(arm, part)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arm", nargs="*"); ap.add_argument("--configs-only", action="store_true")
    ap.add_argument("--pca-dim", type=int, default=512); ap.add_argument("--n-fit", type=int, default=100000)
    a = ap.parse_args(); a.store_dir = STORE_DIR
    arms = a.arm or list(S.ARMS)
    if a.configs_only:
        print([str(emit_config(x, p)) for x in arms for p in ("enc", "orth")]); return
    if a.smoke:
        a.pca_dim, a.n_fit, arms = 32, 3000, a.arm or ["cpgpt_large_locus"]
        a.store_dir = S.outdir("r26", True) / "stores"
        global CFG_DIR
        CFG_DIR = S.outdir("r26", True) / "configs"
    for arm in arms:
        print(json.dumps(split(arm, a), indent=1), flush=True)


if __name__ == "__main__":
    main()
