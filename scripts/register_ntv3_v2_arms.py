#!/usr/bin/env python3
"""Register the two NTv3 v2 arms (R55) once their stores exist, and write their reader configs. Touches no v1 file.

  python scripts/register_ntv3_v2_arms.py [--store-dir data/cache/representations] [--check]

Reads <store-dir>/ntv3_v2_{pre,post}_latent_1mb.h5.json (written by build_ntv3_post_embedding.py: sha256, native_dim, n_motif_mismatch) and writes
  configs/posthoc/ntv3_v2_arms.yaml                              arm ids ntv3_v2_pre / ntv3_v2_post (picked up by embedding_eval.load_arm_specs and, via
                                                                  the file's existence, by scripts/hal/state_info_common.ARMS, as R34 Caduceus)
  configs/experiments/ntv3_v2/masking/<arm>__seed17.yaml          evaluation-network training on validation patients (copy of the v1 post config, seed 17)
  configs/experiments/ntv3_v2/unseen_chr20_22/<arm>__seed17.yaml  same with chr20-22 held out
Outputs of those runs go to outputs/ntv3_v2/ (never into the v1 folders). --check validates the sidecars and prints, writes nothing.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = {  # arm id -> (store stem, family, supervision, source)
    "ntv3_v2_pre": ("ntv3_v2_pre_latent_1mb", "gLM", "self-supervised sequence-only pre-training (revised NTv3 backbone; no functional-track supervision)",
                    "InstaDeepAI/NTv3_pretrained decoder 'embedding' (1024-d) at the CpG cytosine, 1 bp, 1,048,576 bp window"),
    "ntv3_v2_post": ("ntv3_v2_post_latent_1mb", "sequence_to_function", "supervised on 16,262 functional genomics tracks only (revised NTv3 tracks model, 1 Mb); species=human at the head only",
                     "InstaDeepAI/NTv3_tracks_1mb decoder 'embedding' (1024-d) at the CpG cytosine, 1 bp, 1,048,576 bp window"),
}
TEMPLATES = {"masking": "configs/experiments/masking/ntv3_post_latent__seed17.yaml",
             "unseen_chr20_22": "configs/experiments/unseen_chr20_22/ntv3_post_latent__seed17.yaml"}
SEED = 17  # single seed during method search (project rule); v1 arms had 17/42/97


def read_meta(store_dir: Path, stem: str) -> dict:
    p = store_dir / f"{stem}.h5.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run scripts/build_ntv3_post_embedding.py first")
    m = json.loads(p.read_text())
    if m["native_dim"] != 1024 or m["n_missing"] != 0 or m["n_motif_mismatch"] > 0.05 * m["n_loci"]:
        raise SystemExit(f"{p}: unexpected sidecar (dim {m['native_dim']}, missing {m['n_missing']}, motif mismatches {m['n_motif_mismatch']})")
    return m


def reader_config(template: dict, arm: str, store: str, meta: dict, kind: str) -> dict:
    sup, src = ARMS[arm][2], ARMS[arm][3]
    c = copy.deepcopy(template)
    c["representation"] = {**c["representation"], "name": arm, "store_h5": store, "source": src,
                           "provenance": {"patient_specific": False, "supervision": sup, "role": "posthoc", "locus_fit_scope": "external_pretrained",
                                          "dim": int(meta["native_dim"]), "sha256": meta["sha256"]}}
    c["training"]["seed"] = SEED
    c["experiment"]["name"] = f"{arm}_{kind}__seed{SEED}"
    c["experiment"]["output_root"] = f"outputs/ntv3_v2/{kind}/benchmark"
    return c


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store-dir", default="data/cache/representations")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    store_dir = Path(a.store_dir)
    metas = {arm: read_meta(ROOT / store_dir, v[0]) for arm, v in ARMS.items()}
    entries = [dict(id=arm, role="posthoc_comparator", posthoc_comparator=True, family=ARMS[arm][1], store_h5=str(store_dir / f"{ARMS[arm][0]}.h5"),
                    sha256=metas[arm]["sha256"], dim=int(metas[arm]["native_dim"]), dtype="float16",
                    provenance=dict(source=ARMS[arm][3], supervision=ARMS[arm][2], locus_fit_scope="external_pretrained", patient_specific=False, genome_build="GRCh38"))
               for arm in ARMS]
    outs = {ROOT / "configs/posthoc/ntv3_v2_arms.yaml": "# POST-HOC NTv3 v2 latent arms, 1 Mb (auto-written by scripts/register_ntv3_v2_arms.py)\n" + yaml.safe_dump({"arms": entries}, sort_keys=False)}
    for kind, tpl in TEMPLATES.items():
        t = yaml.safe_load((ROOT / tpl).read_text())
        for arm in ARMS:
            outs[ROOT / f"configs/experiments/ntv3_v2/{kind}/{arm}__seed{SEED}.yaml"] = yaml.safe_dump(
                reader_config(t, arm, str(store_dir / f"{ARMS[arm][0]}.h5"), metas[arm], kind), sort_keys=True)
    for p, txt in outs.items():
        print(("would write " if a.check else "wrote ") + str(p.relative_to(ROOT)))
        if not a.check:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt)


if __name__ == "__main__":
    main()
