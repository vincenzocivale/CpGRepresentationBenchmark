"""R58 multi-seed (Vincenzo 2026-12-14): every NTv3-2026 analysis uses the seeds of the 2025 arms of that analysis (17/42/97 where 2025 had three).
R58_MS=1 switches the analysis scripts to it and sends their outputs to *_ms folders (the seed-17 outputs are never rewritten).
R58_SEEDS (default 17,42,97) restricts the seeds; R58_MS=1 R58_SEEDS=17 must reproduce the single-seed files (equivalence check)."""
import json
import os
from pathlib import Path

MS = os.environ.get("R58_MS") == "1"
SEEDS = tuple(int(s) for s in os.environ.get("R58_SEEDS", "17,42,97").split(",")) if MS else (17,)
MANIFESTS = ["configs/experiments/test_ntv3_v2_v1/freeze_manifest.json", "configs/experiments/test_ntv3_v2_ms_v1/freeze_manifest.json"]


def sfx(path):
    """Output folder of a script: <path>_ms in multi-seed mode."""
    return type(path)(f"{path}_ms") if MS else path


def v2_runs(root, seeds=None):
    """{(arm, seed): run dir} of the frozen NTv3-2026 readers (TCGA test freeze of seed 17, plus the multi-seed freeze in MS mode)."""
    root, seeds, out = Path(root), tuple(seeds or SEEDS), {}
    for rel in MANIFESTS[:2 if MS else 1]:
        p = root / rel
        if not p.exists() and (not MS or seeds == (17,)):   # seed-17-only equivalence check needs no multi-seed manifest
            continue
        out |= {(e["arm"], e["seed"]): root / e["run_dir"] for e in json.loads(p.read_text())["runs"].values() if e["seed"] in seeds}
    for a in ("ntv3_v2_pre", "ntv3_v2_post"):
        assert all((a, s) in out for s in seeds), (a, seeds, sorted(out))
    return out
