#!/usr/bin/env python3
"""Generate configs/experiments/unseen_chr20_22/*.yaml: strict chromosome holdout (chr20/21/22).

Each config is the existing seeded TCGA config of the arm (same decoder / optimizer / budget / patient protocol / val view)
with ONLY (plus training.save_epoch_checkpoints: false, disk only): experiment.name, experiment.output_root, experiment.locus_split (heldout_chromosomes + new protocol file).
cpgpt/alphagenome have no seeded config at the 120-epoch budget: they take the raw2492 seeded config and swap the
representation block (copied from their genome-wide config) so all arms share one budget.
"""
from pathlib import Path
import copy
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/experiments"
OUT = CFG / "unseen_chr20_22"
HELD = ["chr20", "chr21", "chr22"]
SEEDS = (17, 42, 97)
RAW = CFG / "regulatory_raw2492/tcga/regulatory_raw2492__seed{s}.yaml"
ARMS = {  # arm -> (seeded source config, representation-source config or None)
    "regulatory_raw2492": (RAW, None),
    "ntv3_post_latent": (CFG / "masking/ntv3_post_latent__seed{s}.yaml", None),
    "ntv3_pre_latent": (CFG / "masking/ntv3_pre_latent__seed{s}.yaml", None),
    "enformer_latent": (CFG / "masking/enformer_latent__seed{s}.yaml", None),
    "sei_latent": (CFG / "masking/sei_latent_s{s}_m50.yaml", None),  # R53a
    "cpgpt_large_locus": (RAW, CFG / "masking/cpgpt_large_genomewide.yaml"),
    "alphagenome_locus": (RAW, CFG / "masking/alphagenome_genomewide.yaml"),
}
OUT.mkdir(parents=True, exist_ok=True)
for arm, (src, repsrc) in ARMS.items():
    for s in SEEDS:
        cfg = yaml.safe_load(Path(str(src).format(s=s)).read_text())
        if repsrc is not None:
            cfg["representation"] = copy.deepcopy(yaml.safe_load(repsrc.read_text())["representation"])
        cfg["experiment"] = {
            "task": "masking",
            "name": f"unseen_chr20_22__{arm}__seed{s}",
            "output_root": "outputs/unseen_chr20_22/benchmark",
            "locus_split": {
                "heldout_fraction": 0.0,
                "heldout_chromosomes": HELD,
                "seed": 17001,
                "protocol_path": "outputs/unseen_chr20_22/loci_protocol_chr20_22.npz",
            },
        }
        assert cfg["training"]["seed"] == s, (arm, s)
        cfg["training"]["save_epoch_checkpoints"] = False  # disk only (best.pt, used for evaluation, is always written); epoch_*.pt are ~3.7 GB per run
        p = OUT / f"{arm}__seed{s}.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print("wrote", p.relative_to(ROOT))
