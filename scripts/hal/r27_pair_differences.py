#!/usr/bin/env python3
"""R27 pair differences (Fig 3d): for each composition-matched pair (variable vs stable CpG), OOF predicted SD of the variable CpG minus that of the stable one, per arm.
Reuses match_pairs and the R25 OOF files of r27_same_sequence_different_state.py; asserts fraction(diff>0, ties 0.5) == pair_auroc of r27/matched_pairs.csv.
Outputs outputs/paper_state_info_v1/r27/{pair_differences,pair_differences_summary}.csv.   python scripts/hal/r27_pair_differences.py
"""
import numpy as np
import pandas as pd

import state_info_common as S
from r27_same_sequence_different_state import match_pairs


def main():
    od = S.outdir("r27", False); r25 = S.outdir("r25", False)
    arms = ["composition"] + sorted(p.name[4:-4] for p in r25.glob("oof_*.npz") if p.name != "oof_composition.npz")
    U = S.universe(); C = S.composition(U, 4, r25); h, l, _ = match_pairs(U, C)
    ids, valid = U.cpg_idx.to_numpy(), U.valid.to_numpy(); ref = pd.read_csv(od / "matched_pairs.csv").set_index("arm")
    out, summ = [], []
    for arm in arms:
        z = np.load(r25 / f"oof_{arm}.npz"); s = np.full(len(U), np.nan)
        assert np.array_equal(z["cpg_idx"], ids[valid]); s[valid] = z["oof"][:, 1]
        d = s[h] - s[l]; frac = ((d > 0) + 0.5 * (d == 0)).mean()
        assert len(d) == 43787 and abs(frac - ref.pair_auroc[arm]) < 5e-4, (arm, len(d), frac, ref.pair_auroc[arm])
        out.append(pd.DataFrame(dict(pair_id=np.arange(len(h)), cpg_var=ids[h], cpg_stable=ids[l], arm=arm, pred_sd_var=s[h], pred_sd_stable=s[l], diff=d)))
        q1, q3 = np.percentile(d, [25, 75])
        summ.append(dict(arm=arm, n=len(d), median_diff=np.median(d), iqr=q3 - q1, q25=q1, q75=q3, frac_pos=frac, pair_auroc=ref.pair_auroc[arm]))
        print(arm, len(d), round(frac, 4), round(ref.pair_auroc[arm], 4), flush=True)
    pd.concat(out).to_csv(od / "pair_differences.csv", index=False)
    pd.DataFrame(summ).to_csv(od / "pair_differences_summary.csv", index=False)


if __name__ == "__main__":
    main()
