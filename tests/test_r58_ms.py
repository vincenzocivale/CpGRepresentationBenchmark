"""R58 multi-seed helper: seeds, manifests and output folders (scripts/hal/r58_ms.py)."""
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hal"))


def _root(path, with_ms):
    path.mkdir(parents=True, exist_ok=True)
    for rel, seeds in (("configs/experiments/test_ntv3_v2_v1", (17,)), ("configs/experiments/test_ntv3_v2_ms_v1", (42, 97))):
        if rel.endswith("ms_v1") and not with_ms:
            continue
        p = path / rel / "freeze_manifest.json"; p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"runs": {f"{a}__seed{s}": {"arm": a, "seed": s, "run_dir": f"runs/{a}/{s}"} for a in ("ntv3_v2_pre", "ntv3_v2_post") for s in seeds}}))
    return path


def _load(monkeypatch, ms, seeds=None):
    monkeypatch.setenv("R58_MS", "1" if ms else "0")
    monkeypatch.delenv("R58_SEEDS", raising=False)
    if seeds:
        monkeypatch.setenv("R58_SEEDS", seeds)
    import r58_ms
    return importlib.reload(r58_ms)


def test_single_seed_default(monkeypatch, tmp_path):
    m = _load(monkeypatch, False)
    assert m.SEEDS == (17,) and m.sfx("out/x") == "out/x"
    assert sorted(m.v2_runs(_root(tmp_path, False))) == [("ntv3_v2_post", 17), ("ntv3_v2_pre", 17)]


def test_multi_seed(monkeypatch, tmp_path):
    m = _load(monkeypatch, True)
    assert m.SEEDS == (17, 42, 97) and m.sfx("out/x") == "out/x_ms"
    assert len(m.v2_runs(_root(tmp_path / "ms", True))) == 6
    with pytest.raises(FileNotFoundError):   # seeds 42/97 requested before the multi-seed freeze exists
        m.v2_runs(_root(tmp_path / "no_ms", False))
    m = _load(monkeypatch, True, "17")       # equivalence check: seed 17 alone needs no multi-seed manifest
    assert len(m.v2_runs(tmp_path / "no_ms")) == 2
