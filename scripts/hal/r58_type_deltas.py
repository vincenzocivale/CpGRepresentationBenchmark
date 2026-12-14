#!/usr/bin/env python3
"""R58: per-tumour-type skill and 'S2F mean minus reference' with the NTv3 2026 arm in the S2F group (test, mask 0.50, saved per-sample errors; no model, no new test read).

Same method as r47_kmer_test_tables.py / r36_caduceus_test_tables.py: TCGA types with >= 10 test samples, skill = 1 - sum(n*mse)/sum(n*mse_ref), delta = mean skill of the four S2F arms
minus the reference, percentile bootstrap over samples (1,000 draws, random.Random(20261019), CI = 25th / 975th sorted draw). References: k-mer composition (R47), Caduceus (R36), CpGPT.
`--s2f 2025` recomputes the published S2F group and must equal data_bench/kmer_test/error_by_type.csv and caduceus/r36__error_by_type.csv (`--check <dir with copies>`).
Inputs: outputs/paper_ntv3v2_test_v1/per_sample.csv (8 v1 arms + 2 v2 arms), paper_kmer_test_v1, paper_caduceus_test_v1 per_sample.csv. Output: outputs/paper_ntv3v2_test_v1/error_by_type_s2f<year>_<ref>.csv
  python scripts/hal/r58_type_deltas.py --s2f 2026
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); import r58_ms  # noqa: E402
R = Path(__file__).resolve().parents[2]; OUT = r58_ms.sfx(R / "outputs/paper_ntv3v2_test_v1")
S2F = {"2025": ["alphagenome_locus", "enformer_latent_native", "ntv3_post_latent_native", "sei_latent_native"],
       "2026": ["alphagenome_locus", "enformer_latent_native", "ntv3_v2_post", "sei_latent_native"]}
REFS = {"kmer": ("kmer_composition", "paper_kmer_test_v1"), "caduceus": ("caduceus_ph_locus", "paper_caduceus_test_v1"), "cpgpt": ("cpgpt_large_locus", None)}


def run(year, ref):
    arm, extra = REFS[ref]; s2f = S2F[year]
    ps = pd.read_csv(OUT / "per_sample.csv", dtype={"mask": str})
    if extra:
        e = pd.read_csv(R / "outputs" / extra / "per_sample.csv", dtype={"mask": str}); ps = pd.concat([ps, e[e.arm == arm]])
    a50 = ps[ps["mask"] == "0.50"].set_index(["arm", "sample_index"])
    meta = pd.read_csv(R / "outputs/encode_atlas_v1/sample_metadata_gdc.csv", keep_default_na=False)
    lab = {int(i): ("NA" if p.startswith("TARGET") else p) for i, p in zip(meta.sample_index, meta.project_gdc)}
    samples = sorted(a50.loc[arm].index)
    sk = lambda a, ss: 1 - sum(a50.loc[(a, s), "mse"] * a50.loc[(a, s), "n"] for s in ss) / sum(a50.loc[(a, s), "mse_ref"] * a50.loc[(a, s), "n"] for s in ss)
    rng, out = random.Random(20261019), []
    for ct in sorted({lab[s] for s in samples} - {"NA"}):
        ss = [s for s in samples if lab[s] == ct]
        if len(ss) < 10:
            continue
        d = lambda q: np.mean([sk(a, q) for a in s2f]) - sk(arm, q)
        bs = sorted(d([rng.choice(ss) for _ in ss]) for _ in range(1000))
        r = {"cancer": ct.replace("TCGA-", ""), "n": len(ss), ref: sk(arm, ss), **{a: sk(a, ss) for a in s2f}, f"delta_S2F_{ref}": d(ss), "delta_lo": bs[24], "delta_hi": bs[974]}
        r[f"{ref}_below_every_S2F"] = bool(all(r[a] > r[ref] for a in s2f)); out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--s2f", choices=list(S2F), default="2026"); ap.add_argument("--check"); a = ap.parse_args()
    if a.check:  # the published S2F group must reproduce the stored 2025 tables (k-mer: per-type delta; Caduceus likewise)
        for ref, f in (("kmer", "kmer_test/error_by_type.csv"), ("caduceus", "caduceus/r36__error_by_type.csv")):
            old = pd.read_csv(Path(a.check) / Path(f).name); new = run("2025", ref)
            assert len(old) == len(new), (ref, len(old), len(new))
            for c in (f"delta_S2F_{ref}" if ref == "kmer" else "delta_S2F_Caduceus", "delta_lo", "delta_hi"):
                assert np.allclose(old[c].to_numpy(float), new[c if c.startswith("delta_l") or c.startswith("delta_h") else f"delta_S2F_{ref}"].to_numpy(float), atol=1e-9), (ref, c)
            print("check ok", ref, flush=True)
    for ref in REFS:
        t = run(a.s2f, ref); t.to_csv(OUT / f"error_by_type_s2f{a.s2f}_{ref}.csv", index=False); print(ref, len(t), "types ->", OUT / f"error_by_type_s2f{a.s2f}_{ref}.csv")
