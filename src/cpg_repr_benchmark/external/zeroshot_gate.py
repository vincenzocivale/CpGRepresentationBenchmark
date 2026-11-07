"""Test authorisation for the zero-shot external validation on GSE90496 (policy ``external_gse90496_zeroshot_v1``; written 2026-10-23).

Installed in the benchmark as src/cpg_repr_benchmark/external/zeroshot_gate.py and dispatched from experiments/eval_layout.py.
Data-free: reads file bytes (sha256) and the freeze manifest only. The TEST split is unlocked for one evaluation config only when:
  * the manifest says freeze_state 'final' and test_set_authorized true;
  * the config's evaluation.test_freeze_run_id is in the manifest and its canonical sha256 equals the frozen one;
  * best.pt, locus/patient protocol, prior, methylation matrix, the code files and the protocol document match their sha256.
The clean-git requirement of the earlier policies is replaced by sha256 of the code files (the benchmark repo has uncommitted changes).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

POLICY = "external_gse90496_zeroshot_v1"
MANIFEST_REL = "outputs/external_gse90496_v1/zeroshot_test/freeze_manifest.json"
_CACHE: dict[tuple[str, float, int], str] = {}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def sha256_file(path: Path, chunk: int = 16 * 1024 * 1024) -> str:
    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_mtime, st.st_size)
    if key not in _CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while b := fh.read(chunk):
                h.update(b)
        _CACHE[key] = h.hexdigest()
    return _CACHE[key]


def canonical_cfg_sha256(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def verify(cfg: dict[str, Any], root: Path | None = None, manifest_path: Path | None = None) -> list[str]:
    root = Path(root) if root else repo_root()
    mp = Path(manifest_path or root / MANIFEST_REL)
    if not mp.is_file():
        return [f"freeze manifest {mp} missing"]
    m = json.loads(mp.read_text())
    problems = []
    if m.get("policy") != POLICY:
        problems.append(f"manifest policy {m.get('policy')!r} != {POLICY!r}")
    if not (m.get("freeze_state") == "final" and m.get("test_set_authorized") is True):
        problems.append(f"manifest not final/authorized ({m.get('freeze_state')!r}, {m.get('test_set_authorized')!r})")
    rid = cfg.get("evaluation", {}).get("test_freeze_run_id")
    entry = m.get("runs", {}).get(rid)
    if entry is None:
        return problems + [f"run id {rid!r} not in the freeze manifest"]
    if canonical_cfg_sha256(cfg) != entry["eval_config_canonical_sha256"]:
        problems.append(f"{rid}: evaluation config differs from the frozen one")
    for key, digest in list(entry["files"].items()) + list(m["shared_files"].items()):
        p = root / key
        if not p.exists():
            problems.append(f"missing {key}")
        elif sha256_file(p) != digest:
            problems.append(f"sha256 mismatch for {key}")
    return problems


def authorizer_from_cfg(cfg: dict[str, Any]) -> Callable[[], None]:
    def _authorize() -> None:
        bad = verify(cfg)
        if bad:
            raise PermissionError(f"GUARD ({POLICY}): " + "; ".join(bad) + " -- the TEST split stays locked")
    return _authorize
