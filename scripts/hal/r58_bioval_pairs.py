#!/usr/bin/env python3
"""R58: all-pair paired contrasts of the bioval-v2 endpoints (FANTOM5 membership, Micro-C H1 contacts, replication timing) with the NTv3 2026 arms.

Same computation as the table behind derived/bioval_all_pair_contrasts.csv of the manuscript: per arm the saved per-endpoint point estimate and 1,000
chromosome-block bootstrap replicates (outputs/**/endpoints/<endpoint>.json + .replicates.npz, never recomputed), delta = A - B on the paired replicates,
two-sided bootstrap p, Holm over the three endpoints of the same pair. `--panel 2026` = the 8-arm panel with NTv3 2026 in place of NTv3 2025; `--panel both` = 10 arms.
`--check <csv>` recomputes the 2025 panel and asserts it equals that csv (the 28 pairs x 3 endpoints of the paper). Output: outputs/r58_bioval_pairs/pairs_<panel>.csv
  PYTHONPATH=src python scripts/hal/r58_bioval_pairs.py --panel 2026 --check /tmp/bioval_all_pair_contrasts.csv
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from cpg_repr_benchmark.bioval_v2_launch.block_bootstrap import contrast, holm_adjust

ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "outputs"
DIR = {a: O / "bioval_v2_posthoc_foundation" / a for a in ("enformer_latent_native", "sei_latent_native", "ntv3_pre_latent_native", "ntv3_post_latent_native", "ntv3_v2_pre", "ntv3_v2_post")}
DIR |= {"alphagenome_locus": O / "biological_validation_v2/posthoc_alphagenome/alphagenome_locus", "regulatory_raw2492": O / "biological_validation_v2/posthoc_dimcontrol/regulatory_raw2492",
        "cpgpt_large_locus": O / "biological_validation_v2/bioval-v2-protocol-freeze-v1/cpgpt_large_locus", "deepcpg_dna_locus": O / "biological_validation_v2/bioval-v2-protocol-freeze-v1/deepcpg_dna_locus"}
CLASS = {"alphagenome_locus": "S2F", "enformer_latent_native": "S2F", "sei_latent_native": "S2F", "ntv3_post_latent_native": "S2F", "ntv3_v2_post": "S2F",
         "cpgpt_large_locus": "MSM", "deepcpg_dna_locus": "MSM", "ntv3_pre_latent_native": "gLM", "ntv3_v2_pre": "gLM", "regulatory_raw2492": "Measured"}
LABEL = {"alphagenome_locus": "AlphaGenome", "cpgpt_large_locus": "CpGPT", "deepcpg_dna_locus": "DeepCpG", "regulatory_raw2492": "ENCODE annotations", "enformer_latent_native": "Enformer",
         "ntv3_post_latent_native": "NTv3-post-2025", "ntv3_v2_post": "NTv3-post-2026", "ntv3_pre_latent_native": "NTv3-pre-2025", "ntv3_v2_pre": "NTv3-pre-2026", "sei_latent_native": "Sei"}
EP = {"fantom5_membership": "auroc_oof_bg_enh5k", "microc_H1_intra10kb": "auroc_contact_vs_noncontact", "rt_consensus": "spearman_oof_consensus"}
P25 = ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "cpgpt_large_locus", "deepcpg_dna_locus", "ntv3_pre_latent_native", "regulatory_raw2492", "sei_latent_native"]
P26 = [{"ntv3_post_latent_native": "ntv3_v2_post", "ntv3_pre_latent_native": "ntv3_v2_pre"}.get(a, a) for a in P25]
PANEL = {"2025": P25, "2026": P26, "both": P25[:3] + ["ntv3_v2_post"] + P25[3:6] + ["ntv3_v2_pre", "regulatory_raw2492", "sei_latent_native"]}


def load(arm, ep, stat):
    j = json.loads((DIR[arm] / "endpoints" / f"{ep}.json").read_text()); z = np.load(DIR[arm] / "endpoints" / f"{ep}.replicates.npz")
    return j["stats"][stat]["value"], z[stat]


def pairs(arms):
    D = {(a, ep): load(a, ep, st) for a in arms for ep, st in EP.items()}; rows = []
    for a, b in itertools.combinations(sorted(arms, key=LABEL.get), 2):  # orientation of the paper table: sorted by display name
        grp = []
        for ep, st in EP.items():
            (va, ra), (vb, rb) = D[a, ep], D[b, ep]; c = contrast(va, ra, vb, rb)
            grp.append(dict(arm_a=a, arm_b=b, class_a=CLASS[a], class_b=CLASS[b], endpoint=ep, stat=st, value_a=va, value_b=vb, delta=c["delta"], ci_lo=c["ci_lo"], ci_hi=c["ci_hi"], p=c["p"]))
        h = holm_adjust({r["endpoint"]: r["p"] for r in grp})
        rows += [dict(r, holm_p=h[r["endpoint"]]) for r in grp]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--panel", choices=list(PANEL), default="2026"); ap.add_argument("--check"); a = ap.parse_args()
    if a.check:  # the 2025 panel must reproduce the paper's table
        ref = pd.read_csv(a.check); new = pairs(PANEL["2025"]); assert len(ref) == len(new) == 84
        m = ref.merge(new, on=["arm_a", "arm_b", "endpoint"], suffixes=("", "_n")); assert len(m) == 84
        for c in ("value_a", "value_b", "delta", "ci_lo", "ci_hi", "p", "holm_p"): assert np.allclose(m[c], m[c + "_n"], atol=1e-9, rtol=0), c
        print("check ok: the 2025 panel reproduces", a.check, flush=True)
    out = O / "r58_bioval_pairs"; out.mkdir(exist_ok=True); d = pairs(PANEL[a.panel]); d.to_csv(out / f"pairs_{a.panel}.csv", index=False); print(d.shape, "->", out / f"pairs_{a.panel}.csv")
