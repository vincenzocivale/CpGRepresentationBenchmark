#!/usr/bin/env python3
"""R58: paired test-set contrasts of the NTv3 2026 readers (seed 17) on the SAVED one-shot TEST predictions of R55 (no new test read, no model run).

Same code and bootstrap as r55_ntv3v2_test_tables.py / analyze_test_confirmation_v2.py (delta MSE = arm - reference, 2,000 patient x 1-Mb-block draws, RNG 17;
comparators = their seed-17 runs, the 2026 readers have one seed). Contrasts: each 2026 arm vs CpGPT, DeepCpG and measured chromatin (R58-P1, Holm over these 6),
post vs pre 2026 (reproduces r55's row), and each 2026 arm vs its 2025 counterpart. Output: outputs/paper_ntv3v2_test_v1/paired_delta_mse_test_ntv3v2_all.csv
  PYTHONPATH=src:scripts:scripts/hal python scripts/hal/r58_test_contrasts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import state_info_common as S

sys.path.insert(0, str(S.ROOT / "scripts"))
import analyze_test_confirmation_v2 as A  # noqa: E402
import error_anatomy_genomic as E  # noqa: E402
from cpg_repr_benchmark.data.methylation import read_axis  # noqa: E402
from cpg_repr_benchmark.encode_atlas.statistics import prediction_table  # noqa: E402

R = S.ROOT; OUT = R / "outputs/paper_ntv3v2_test_v1"
PRE, POST = "ntv3_v2_pre", "ntv3_v2_post"
runs = {e["arm"]: R / e["run_dir"] for e in json.loads((R / "configs/experiments/test_ntv3_v2_v1/freeze_manifest.json").read_text())["runs"].values()}
runs |= {a: d for (a, s), d in E.run_dirs(R).items() if s == 17}
cfg0 = yaml.safe_load((runs[PRE] / "resolved_config.yaml").read_text()); _, names = read_axis(R / cfg0["dataset"]["methylation_h5"])
registry = pd.read_parquet(R / "outputs/encode_atlas_v1/loci.parquet")


def tab(rd):
    with np.load(rd / "evaluation/test/seen/mask_0.50/predictions.npz") as h:
        return prediction_table({x: h[x] for x in h.files}, registry, names)


T = {}
def table(a):
    T.setdefault(a, tab(runs[a])); return T[a]


CON = [("R58-P1", a, r) for a in (POST, PRE) for r in (A.REF, A.CPGPT, A.DEEP)] + [("R58-P2", POST, PRE), ("R58-X", POST, A.NTV3_POST), ("R58-X", PRE, A.NTV3_PRE)]
rows = []
for fam, arm, ref in CON:
    c = A.cells(table(ref), table(arm)); pt, base, est = A.boot_cells(c, 2000, 17); ci, p = A.ci_p(pt, est)
    rows.append({"family": fam, "arm": arm, "reference": ref, "seed": 17, "delta_mse": pt, "rel_delta_mse": pt / base, "ci_lo": ci[0], "ci_hi": ci[1], "p_boot": p, "n_pairs": c["n_pairs"], "n_obs": c["n_obs"]})
    print(fam, arm, "vs", ref, f"{pt:+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}] rel {pt / base:+.3f}", flush=True)
d = pd.DataFrame(rows); m = d.family == "R58-P1"; d["holm_p"] = np.nan; d.loc[m, "holm_p"] = A.holm(d.loc[m, "p_boot"].to_numpy())
old = pd.read_csv(OUT / "paired_delta_mse_test_ntv3v2.csv").query("version == 'v2'").iloc[0]; r = d[d.family == "R58-P2"].iloc[0]
assert np.isclose(r.delta_mse, old.delta_mse, rtol=1e-9) and np.isclose(r.ci_lo, old.ci_lo, rtol=1e-9), "post vs pre 2026 row of r55 not reproduced"
d.to_csv(OUT / "paired_delta_mse_test_ntv3v2_all.csv", index=False); print("wrote", OUT / "paired_delta_mse_test_ntv3v2_all.csv")
