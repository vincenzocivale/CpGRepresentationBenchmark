import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hal"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpg_repr_benchmark.experiments import ntv3v2_gate as G  # noqa: E402


def test_gate_locked_without_final_manifest(tmp_path):
    cfg = {"evaluation": {"patient_view": "test", "output_layout": "split_dirs", "test_freeze_run_id": "ntv3_v2_post__seed17"}}
    assert any("missing" in p for p in G.verify(cfg, root=tmp_path))  # no manifest: TEST stays locked
    mp = tmp_path / G.MANIFEST_REL
    mp.parent.mkdir(parents=True)
    mp.write_text(json.dumps({"policy": G.POLICY, "freeze_state": "draft", "test_set_authorized": False, "runs": {}, "shared_files": {}}))
    bad = G.verify(cfg, root=tmp_path)
    assert any("not final" in p for p in bad) and any("not in the freeze manifest" in p for p in bad)


def test_eval_script_arms_and_cli():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ntv3v2_test_eval", Path(__file__).resolve().parents[1] / "scripts/hal/ntv3v2_test_eval.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.ARMS == ["ntv3_v2_pre", "ntv3_v2_post"] and m.SEEDS == (17,) and "{arm}" in m.CTL and "ntv3v2_test_eval.py" in " ".join(m.CODE_FILES)
