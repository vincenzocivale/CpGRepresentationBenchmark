#!/usr/bin/env python3
"""Pre-test freeze record for the POST-HOC GSE40279 arms (Enformer, Sei, NTv3-pre, NTv3-post, raw2492), written BEFORE any test access.
Same layout as scripts/posthoc_external_freeze_alphagenome.py, for 5 arms x 3 seeds. Test is NOT accessed and NOT authorized here.
  python scripts/posthoc_external_freeze_foundation.py"""
import json, sys
from datetime import datetime, timezone
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import torch
from cpg_repr_benchmark.external.io import sha256_file
from cpg_repr_benchmark.external.freeze import MANIFEST_REL
B = ROOT / "outputs/external_reconstruction_posthoc_foundation/benchmark/masking/external_gse40279_v1"
OUT = ROOT / "configs/posthoc/external_foundation_freeze.json"
ARMS = ["enformer_latent_native", "sei_latent_native", "ntv3_pre_latent_native", "ntv3_post_latent_native", "regulatory_raw2492"]
man = json.loads((ROOT / MANIFEST_REL).read_text())
shas = {k: sha256_file(ROOT / man["files"][k]) for k in ("patient_protocol_npz", "locus_protocol_npz", "dataset_h5")}
assert all(shas[k] == man["files_sha256"][k] for k in shas), "frozen external data differ from the freeze manifest"
rec = {"schema": "posthoc_external_foundation_freeze/1", "posthoc_comparator": True, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "statement": ("These 5 arms were added AFTER the original-arm and AlphaGenome GSE40279 test results were known and after TCGA validation metrics "
                     "of these arms were seen (panel chosen in docs/CONFIRMATORY_FREEZE_V2.md). Their GSE40279 test set has never been accessed at the time of "
                     "this record. Exactly one test evaluation per frozen seed/checkpoint on the original 66 test subjects, same fractions; no retraining, "
                     "reselection or post-test tuning. Test access requires explicit user authorization (not given at the time of this record)."),
       "test_accessed": False, "test_authorized": False, "frozen_manifest": MANIFEST_REL, "frozen_data_sha256": shas,
       "mask_fractions": man["mask_fractions"], "arms": {}}
for arm in ARMS:
    cfg0 = yaml.safe_load((ROOT / f"configs/experiments/posthoc_external/{arm}__seed17.yaml").read_text())["representation"]
    store = cfg0["store_h5"]; ssha = sha256_file(ROOT / store); assert ssha == cfg0["provenance"]["sha256"], arm
    a = {"store_h5": store, "store_sha256": ssha, "seeds": {}}
    for seed in (17, 42, 97):
        runs = sorted((B / arm / f"native_frozen/seed_{seed}").iterdir()); assert len(runs) == 1, (arm, seed)
        d = runs[0]
        assert (d / "evaluation/validation/summary.json").is_file() and not (d / "evaluation/test").exists(), (arm, seed)
        cfgp = ROOT / f"configs/experiments/posthoc_external/{arm}__seed{seed}.yaml"
        ck = torch.load(d / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        a["seeds"][str(seed)] = {"run_dir": str(d.relative_to(ROOT)), "config": str(cfgp.relative_to(ROOT)), "config_sha256": sha256_file(cfgp),
            "resolved_config_sha256": sha256_file(d / "resolved_config.yaml"), "best_pt_sha256": sha256_file(d / "checkpoints/best.pt"),
            "best_epoch_0based": int(ck["epoch"]), "prior_logit_sha256": sha256_file(d / "prior_logit.npy"),
            "patient_split_sha256": sha256_file(d / "patient_split.npz"), "locus_split_sha256": sha256_file(d / "locus_split.npz"),
            "experiment_code_git_commit": json.loads((d / "experiment.json").read_text())["code_git_commit"]}
    rec["arms"][arm] = a
OUT.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
print({a: {s: v["best_epoch_0based"] for s, v in x["seeds"].items()} for a, x in rec["arms"].items()})
