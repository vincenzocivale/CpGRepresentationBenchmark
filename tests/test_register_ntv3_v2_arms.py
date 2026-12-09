import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import register_ntv3_v2_arms as R  # noqa: E402


@pytest.fixture
def store_dir(tmp_path, monkeypatch):
    for arm, (stem, *_ ) in R.ARMS.items():
        (tmp_path / f"{stem}.h5.json").write_text(json.dumps(dict(sha256=arm[-3:] * 21 + "a", native_dim=1024, n_missing=0, n_loci=408399, n_motif_mismatch=0)))
    monkeypatch.setattr(R, "ROOT", tmp_path)
    for tpl in R.TEMPLATES.values():  # real v1 templates, copied so the registration runs against a scratch root
        (tmp_path / tpl).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / tpl).write_text((Path(__file__).resolve().parents[1] / tpl).read_text())
    return tmp_path


def test_register_writes_arms_and_seed17_configs_without_touching_v1(store_dir):
    R.main(["--store-dir", "."])
    arms = yaml.safe_load((store_dir / "configs/posthoc/ntv3_v2_arms.yaml").read_text())["arms"]
    assert [a["id"] for a in arms] == ["ntv3_v2_pre", "ntv3_v2_post"] and all(a["dim"] == 1024 and len(a["sha256"]) == 64 for a in arms)
    for kind in R.TEMPLATES:
        for arm in R.ARMS:
            c = yaml.safe_load((store_dir / f"configs/experiments/ntv3_v2/{kind}/{arm}__seed17.yaml").read_text())
            assert c["training"]["seed"] == 17 and c["representation"]["name"] == arm and c["representation"]["provenance"]["dim"] == 1024
            assert c["experiment"]["output_root"].startswith("outputs/ntv3_v2/") and "ntv3_post" not in c["experiment"]["name"]
    unseen = yaml.safe_load((store_dir / "configs/experiments/ntv3_v2/unseen_chr20_22/ntv3_v2_post__seed17.yaml").read_text())
    assert unseen["experiment"]["locus_split"]["heldout_chromosomes"] == ["chr20", "chr21", "chr22"]


def test_check_writes_nothing_and_bad_sidecar_stops(store_dir):
    R.main(["--store-dir", ".", "--check"])
    assert not (store_dir / "configs/posthoc").exists()
    p = store_dir / "ntv3_v2_pre_latent_1mb.h5.json"
    p.write_text(json.dumps(dict(sha256="x", native_dim=1536, n_missing=0, n_loci=1, n_motif_mismatch=0)))
    with pytest.raises(SystemExit):
        R.main(["--store-dir", ".", "--check"])
