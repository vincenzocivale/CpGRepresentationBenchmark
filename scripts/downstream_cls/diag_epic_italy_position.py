"""Diagnostic: can betas predict Sentrix column (C01 vs C02) / sex, with the same split? Compares to label AUC."""
import sys, numpy as np, pandas as pd, h5py
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "scripts/downstream_cls"); import prep_epic_italy as P
ph = pd.read_parquet(P.PROC / "phenotypes.parquet"); sp = P.make_split(ph)
with h5py.File(P.PROC / "methylation.h5") as f: X = f["beta"][:]; chrom = f["chrom"][:].astype(str)
X = X[:, chrom != "chrM"]; tr, te = sp == "train", sp == "test"
mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-3
var = np.nan_to_num(X[tr], nan=np.nanmean(X[tr])).var(0); cols = np.argsort(-var)[:20000]
Z = np.nan_to_num((X[:, cols] - mu[cols]) / sd[cols])
col = ph.sentrix_pos.str[-3:].eq("C01").astype(int).to_numpy(); sex = (ph.gender == "M").astype(int).to_numpy()
out = {}
for nm, y in [("label", ph.disease_label.to_numpy()), ("chip_column_C01", col), ("male", sex)]:
    best = max(((roc_auc_score(y[sp == "val"], LogisticRegression(C=C, max_iter=300).fit(Z[tr], y[tr]).predict_proba(Z[sp == "val"])[:, 1]), C) for C in (1e-5, 1e-4, 1e-3, 1e-2)))
    m = LogisticRegression(C=best[1], max_iter=300).fit(Z[tr], y[tr]); out[nm] = {"val_auc": best[0], "C": best[1], "test_auc": roc_auc_score(y[te], m.predict_proba(Z[te])[:, 1])}
    if nm == "chip_column_C01": pc = m.predict_proba(Z)[:, 1]
out["corr_between_pred_column_and_label_test"] = float(np.corrcoef(pc[te], ph.disease_label.to_numpy()[te])[0, 1])
print(out); import json; json.dump(out, open("outputs/downstream_cls/epic_italy/diag_position.json", "w"), indent=1)
