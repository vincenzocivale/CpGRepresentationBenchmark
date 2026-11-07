#!/usr/bin/env python3
"""Config generator for an external reconstruction cohort (generalised 2026-10-23 from external_gse55763_configs.py). Does NOT launch anything.

Run from the benchmark repo root on hal:  PYTHONPATH=src python scripts/hal/external_cohort_configs.py --cohort gse90496 generate [--seeds 17 42 97]

Template of each run = resolved_config.yaml of the FROZEN TCGA run of the same arm and seed (paths in
configs/experiments/test_confirmation_v2/freeze_manifest.yaml), so model, optimiser, 120 epochs, batch size, mask fractions, mask seed, panel,
prior policy, checkpoint rule and representation block are copied verbatim. Only the dataset fields (and output location / checkpoint housekeeping)
may differ; `check` fails on any other difference. The evaluation block stays validation-only (patient_view and require_patient_view =
validation), so these configs cannot read the test split.

  generate   write outputs/external_<cohort>_v1/configs/<arm>__seed<S>.yaml, queue.txt and run_queue.sh (sequential, one run at a time, GPU lock)
  check      regenerate in memory and compare with the files; report undeclared differences vs the TCGA templates
  plan       print the run list and the time/GPU estimate
Controls (--controls): constant, Gaussian-128, per-locus lookup and PCA-128 of the main arms, built from configs/experiments/b1_b2/*.yaml
(stores are patient-agnostic and fitted on TCGA train loci only, hence reusable). Lookup arms need scripts/run_b1b2_arm.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml"
COHORT = None          # set in main(): e.g. "gse90496"
PROTOCOL_DIR = OUT = CFG_DIR = None
BENCH_ROOT = None


def set_cohort(c: str) -> None:
    global COHORT, PROTOCOL_DIR, OUT, CFG_DIR, BENCH_ROOT
    COHORT = c
    OUT = REPO / f"outputs/external_{c}_v1"
    PROTOCOL_DIR = OUT / "protocol"
    CFG_DIR = OUT / "configs"
    BENCH_ROOT = f"outputs/external_{c}_v1/benchmark"
GPU_LOCK = "/data2/home/vcivale/.gpu_extract.lock"
ARMS = ["regulatory_raw2492", "cpgpt_large_locus", "deepcpg_dna_locus", "alphagenome_locus", "enformer_latent_native",
        "ntv3_post_latent_native", "ntv3_pre_latent_native", "sei_latent_native"]
SEEDS = [17, 42, 97]
CONTROLS = ["b1_constant", "b2_gauss_d128", "b1_lookup"] + [f"b2_{a}_pca128" for a in
            ("regulatory_raw2492", "enformer_latent_native", "alphagenome_locus", "cpgpt_large_locus", "ntv3_post_latent_native",
             "ntv3_pre_latent_native", "sei_latent_native")]
ALLOWED_DIFF = frozenset({
    "experiment.name", "experiment.output_root", "experiment.locus_split.protocol_path",
    "dataset.name", "dataset.methylation_h5", "dataset.patient_protocol",
    "training.save_epoch_checkpoints", "training.save_last_checkpoint",
})
# per-run estimates (hal, A100 shared; TCGA arms took ~3.1 min/epoch there). External epochs: ceil(n_train/8) updates instead of 918.
TCGA_MIN_PER_EPOCH_HAL = 3.1
UPDATE_RATIO = {"gse55763": 267 / 918, "gse90496": 280 / 918}


def flat(d, p=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{p}{k}."))
        return out
    return {p[:-1]: d}


def dataset_block() -> dict:
    return yaml.safe_load((PROTOCOL_DIR / "dataset.yaml").read_text())


def template(arm: str, seed: int) -> tuple[dict, str]:
    """(config of the frozen TCGA run / control template, script name)."""
    if arm in ARMS:
        m = yaml.safe_load(MANIFEST.read_text())
        run = m["runs"][f"{arm}__seed{seed}"]
        return yaml.safe_load((REPO / run["resolved_config"]).read_text()), "run_masking_benchmark.py"
    cfg = yaml.safe_load((REPO / f"configs/experiments/b1_b2/{arm}__seed{seed}.yaml").read_text())
    return cfg, ("run_b1b2_arm.py" if cfg["representation"].get("locus_adapter") else "run_masking_benchmark.py")


def build(arm: str, seed: int) -> tuple[dict, dict, str]:
    tpl, script = template(arm, seed)
    ds = dataset_block()
    cfg = json.loads(json.dumps(tpl))   # deep copy
    cfg["experiment"]["name"] = f"external_{COHORT}_{arm}__seed{seed}"
    cfg["experiment"]["output_root"] = BENCH_ROOT
    cfg["experiment"]["locus_split"]["protocol_path"] = ds["locus_protocol"]
    cfg["dataset"].update(name=ds["name"], methylation_h5=ds["methylation_h5"], patient_protocol=ds["patient_protocol"])
    cfg["training"].update(save_epoch_checkpoints=False, save_last_checkpoint=False)
    ev = cfg["evaluation"]
    assert ev.get("patient_view") == "validation" and ev.get("require_patient_view", "validation") == "validation", "template must be validation-only"
    ev["require_patient_view"] = "validation"
    ev["patient_view"] = "validation"
    ev.pop("test_authorization", None)
    cfg["training"]["seed"] = int(seed)
    return cfg, tpl, script


def undeclared(cfg: dict, tpl: dict) -> list[str]:
    a, b = flat(tpl), flat(cfg)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    return sorted(diff - ALLOWED_DIFF - {"evaluation.require_patient_view"})


def jobs(seeds, controls):
    out = [(a, s) for s in seeds for a in ARMS]
    if controls:
        out += [(c, s) for s in ([17] if controls == "seed17" else seeds) for c in CONTROLS]
    return out


def cmd_generate(a) -> int:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for arm, seed in jobs(a.seeds, a.controls):
        cfg, tpl, script = build(arm, seed)
        bad = undeclared(cfg, tpl)
        if bad:
            raise SystemExit(f"{arm}/seed{seed}: undeclared differences vs the TCGA template: {bad}")
        p = CFG_DIR / f"{arm}__seed{seed}.yaml"
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        lines.append((f"{arm}__seed{seed}", script, str(p.relative_to(REPO))))
    (OUT / "queue.txt").write_text("\n".join(f"{n}\t{s}\t{c}" for n, s, c in lines) + "\n")
    sh = ["#!/usr/bin/env bash", "# One run at a time under the shared GPU lock; idempotent (.done markers). Validation only.",
          f"cd {REPO}", f"mkdir -p outputs/external_{COHORT}_v1/logs", "PY=$HOME/miniconda3/envs/cpg-repr-benchmark/bin/python",
          "while IFS=$'\\t' read -r name script cfg; do",
          f"  [ -e outputs/external_{COHORT}_v1/logs/$name.done ] && {{ echo \"skip $name\"; continue; }}",
          "  echo \"$(date +%T) START $name\"",
          f"  PYTHONPATH=src flock {GPU_LOCK} nice -n 10 $PY scripts/$script --config $cfg --mode all > outputs/external_{COHORT}_v1/logs/$name.log 2>&1",
          "  rc=$?; echo \"$(date +%T) END $name rc=$rc\"",
          f"  [ $rc = 0 ] && touch outputs/external_{COHORT}_v1/logs/$name.done || echo \"FAILED $name (kept going)\"",
          f"done < outputs/external_{COHORT}_v1/queue.txt"]
    (OUT / "run_queue.sh").write_text("\n".join(sh) + "\n")
    print(f"wrote {len(lines)} configs, queue.txt and run_queue.sh under {OUT.relative_to(REPO)}; nothing launched")
    return 0


def cmd_check(a) -> int:
    bad = []
    for arm, seed in jobs(a.seeds, a.controls):
        p = CFG_DIR / f"{arm}__seed{seed}.yaml"
        if not p.is_file():
            bad.append(f"{p.name} missing")
            continue
        cfg, tpl, _ = build(arm, seed)
        if yaml.safe_load(p.read_text()) != cfg:
            bad.append(f"{p.name} stale")
        extra = undeclared(cfg, tpl)
        if extra:
            bad.append(f"{p.name}: undeclared differences {extra}")
    print(json.dumps({"problems": bad}, indent=1))
    return 1 if bad else 0


def cmd_plan(a) -> int:
    js = jobs(a.seeds, a.controls)
    h = 120 * TCGA_MIN_PER_EPOCH_HAL * UPDATE_RATIO[COHORT] / 60
    print(f"{len(js)} runs; ~{h:.1f} h per run on hal at the TCGA pace of {TCGA_MIN_PER_EPOCH_HAL} min/epoch x {UPDATE_RATIO[COHORT]:.2f} updates "
          f"=> ~{len(js) * h:.0f} h in sequence (range {len(js) * h * 0.6:.0f}-{len(js) * h * 1.5:.0f} h with the GPU shared); GPU memory ~3 GB per run")
    for arm, seed in js:
        print(f"  {arm}__seed{seed}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=["gse55763", "gse90496"])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("generate", cmd_generate), ("check", cmd_check), ("plan", cmd_plan)):
        s = sub.add_parser(n)
        s.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
        s.add_argument("--controls", nargs="?", const="all", choices=["seed17", "all"], default=None,
                       help="add the B1/B2 controls: 'seed17' (seed 17 only) or 'all' (all seeds)")
        s.set_defaults(fn=f)
    a = ap.parse_args()
    set_cohort(a.cohort)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
