#!/usr/bin/env python3
"""Generate the 15 post-hoc GSE40279 validation configs (5 arms x seeds 17/42/97) from the frozen AlphaGenome post-hoc external config
(same dataset/protocols/model/training/evaluation blocks) swapping ONLY experiment name/output_root and the representation block
(taken verbatim from configs/experiments/test_confirmation_v2). patient_view stays 'validation' (test locked)."""
import copy, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ARMS = ["enformer_latent_native", "sei_latent_native", "ntv3_pre_latent_native", "ntv3_post_latent_native", "regulatory_raw2492"]
OUT = ROOT / "configs/experiments/posthoc_external"
for arm in ARMS:
    for seed in (17, 42, 97):
        base = yaml.safe_load((ROOT / f"configs/experiments/posthoc_alphagenome/external/alphagenome_locus__seed{seed}.yaml").read_text())
        rep = yaml.safe_load((ROOT / f"configs/experiments/test_confirmation_v2/{arm}__seed{seed}.yaml").read_text())["representation"]
        c = copy.deepcopy(base)
        c["representation"] = rep
        c["experiment"]["name"] = f"posthoc_external_{arm}__seed{seed}"
        c["experiment"]["output_root"] = "outputs/external_reconstruction_posthoc_foundation/benchmark"
        assert c["training"]["seed"] == seed and c["evaluation"]["patient_view"] == "validation"
        (OUT / f"{arm}__seed{seed}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
print("ok")
