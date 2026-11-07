#!/usr/bin/env python3
"""Zero-shot transfer of a FROZEN TCGA checkpoint to an external cohort, validation split only (2026-10-22; --cohort added 2026-10-23).

The TCGA best.pt (selected on TCGA validation, never retrained) is applied to the external validation subjects with the prior recomputed
on the external TRAIN subjects (the prior_logit.npy that the external run of the same arm produced; it depends only on the protocol, so it is
identical for all arms). Nothing is written into any frozen run directory: a shadow run directory holds only symlinks.

  python scripts/hal/external_transfer_probe.py --arm regulatory_raw2492 --seeds 17 [--split validation]

Reads : configs/experiments/test_confirmation_v2/freeze_manifest.yaml (TCGA best.pt of the arm), the external run dir of the same arm
        (resolved_config.yaml, patient/locus split, prior_logit.npy) under outputs/external_<cohort>_v1/benchmark/.
Writes: outputs/external_<cohort>_v1/transfer_probe/<arm>/seed_<seed>/{shadow,configs}; summary printed.
The test split is refused. Exploratory; does not replace the pre-specified protocol.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
MANIFEST = ROOT / "configs/experiments/test_confirmation_v2/freeze_manifest.yaml"


def ext_run_dir(cohort: str, arm: str, seed: int) -> Path:
    hits = sorted(glob.glob(str(ROOT / f"outputs/external_{cohort}_v1/benchmark/masking/external_{cohort}_v1/{arm}/*/seed_{seed}/*")))
    hits = [h for h in hits if (Path(h) / "prior_logit.npy").exists()]
    if not hits:
        raise SystemExit(f"no external run directory with a prior yet for {arm} seed {seed}")
    return Path(hits[-1])


def find_mse(d, frac="mask_0.50"):
    if isinstance(d, dict):
        if frac in d:
            return d[frac]
        for v in d.values():
            r = find_mse(v, frac)
            if r:
                return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--split-from-arm", default=None, help="external run whose split and prior are used (they depend only on the protocol)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[17])
    ap.add_argument("--split", default="validation", choices=["validation"])
    a = ap.parse_args()
    import run_masking_benchmark as rmb

    man = yaml.safe_load(MANIFEST.read_text())
    for seed in a.seeds:
        tcga = man["runs"][f"{a.arm}__seed{seed}"]
        ext = ext_run_dir(a.cohort, a.split_from_arm or a.arm, seed)
        base = ROOT / f"outputs/external_{a.cohort}_v1/transfer_probe" / a.arm / f"seed_{seed}"
        sh = (base / "shadow").resolve()
        assert ext.resolve() not in sh.parents and Path(ROOT / tcga["run_dir"]).resolve() not in sh.parents
        (sh / "checkpoints").mkdir(parents=True, exist_ok=True)
        for rel, src in (("locus_split.npz", ext / "locus_split.npz"), ("patient_split.npz", ext / "patient_split.npz"),
                         ("prior_logit.npy", ext / "prior_logit.npy"), ("checkpoints/best.pt", ROOT / tcga["best_pt"])):
            link = sh / rel
            if not link.exists():
                link.symlink_to(Path(src).resolve())
        ecfg = yaml.safe_load((ext / "resolved_config.yaml").read_text())
        # everything (model, representation, masking) from the frozen TCGA run; only the data and the locus protocol from the cohort
        cfg = yaml.safe_load((ROOT / tcga["resolved_config"]).read_text())
        cfg["dataset"] = ecfg["dataset"]
        cfg["experiment"]["locus_split"] = ecfg["experiment"]["locus_split"]
        cfg["experiment"]["name"] = f"transfer_probe_{a.arm}__seed{seed}"
        cfg["experiment"]["output_root"] = str(base / "_unused")
        ev = cfg["evaluation"]
        ev.update(patient_view="validation", save_predictions=True, preserve_run_files=True, allow_overwrite_split_dir=False, output_layout="split_dirs")
        for k in ("test_authorization", "test_freeze_manifest", "test_freeze_run_id"):
            ev.pop(k, None)
        ev["require_patient_view"] = "validation"
        cfgp = base / "configs" / "eval.yaml"
        cfgp.parent.mkdir(parents=True, exist_ok=True)
        cfgp.write_text(yaml.safe_dump(cfg, sort_keys=False))
        summ = sh / "evaluation/validation/summary.json"
        if not summ.exists():
            sys.argv = ["run_masking_benchmark.py", "--config", str(cfgp), "--mode", "evaluate", "--run-dir", str(sh)]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rmb.main()
        s = json.loads(summ.read_text())
        for frac in ("mask_0.15", "mask_0.50", "mask_0.90"):
            m = find_mse(s, frac)
            if m:
                print(f"{a.arm} seed {seed} {frac}: mse {m['mse']:.6f} prior {m['prior_mse']:.6f} skill {m['skill_vs_prior']:+.4f} mac_pcc {m['mac_pcc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
