"""R74 (T2 audit): composition design variants for the 1,370-feature linear probe. Patches state_info_common.comp_design.
 a  PCA-512 of the UNSCALED frequencies (as in c1370 today; calls the original)
 b  z-score each column on the training chromosomes of the outer fold, then PCA-512 (same pca_fold: <= 60,000 rows, seed 1000+f, pca_lowrank niter 4)
 c  no PCA: the 1,370 raw columns (the probes z-score them on the training chromosomes and fit the same ridge)
Used with COMP_FEATURES=c1370. Never touches other arms."""
import os
import numpy as np
import state_info_common as S

VARIANT = os.environ["R74_VARIANT"]
assert VARIANT in ("a", "b", "c") and S.FEAT == "c1370"
S.SUF = f"_c1370_r74{VARIANT}"  # every analysis folder gets its own suffix; composition-independent files are linked from the k4 folders by S.outdir
_orig = S.comp_design


def comp_design(C, U, f, dim, n_fit, cache_dir, rows=None):
    if VARIANT == "a":
        return _orig(C, U, f, dim, n_fit, cache_dir, rows)
    X = C
    if VARIANT == "b":
        tr = U.fold.to_numpy() != f
        mu, sd = C[tr].mean(0, dtype=np.float64), C[tr].std(0, dtype=np.float64); sd[sd == 0] = 1
        X = ((C - mu) / sd).astype(np.float32)
        X = S.project(X, S.pca_fold("composition_z_c1370", S._Arr(X, U), U, f, dim, n_fit, cache_dir))
    return X if rows is None else X[rows]


S.comp_design = comp_design
