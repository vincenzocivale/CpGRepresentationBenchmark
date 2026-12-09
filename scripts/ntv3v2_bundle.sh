#!/bin/bash
# R55 bundle of code + inputs for the NTv3 v2 extraction on another machine.
#   build (on hal, from the repo root):  scripts/ntv3v2_bundle.sh build [OUTDIR=/data2/home/vcivale/bundles/ntv3v2_r55]
#   setup (on the GPU machine, from the copied bundle dir):  bash setup.sh   (env: W=workdir [~/ntv3v2_r55], PY=python3, PIP=1|0, SKIP_MODELS=1)
set -euo pipefail
cmd=${1:-}; shift || true
case "$cmd" in
build)
  OUT=${1:-/data2/home/vcivale/bundles/ntv3v2_r55}; mkdir -p "$OUT"
  # code: package, extractor, its test, pins, runbook (tracked files of HEAD only)
  git archive --format=tar.gz -o "$OUT/code.tar.gz" HEAD src pyproject.toml scripts/build_ntv3_post_embedding.py scripts/ntv3v2_bundle.sh \
      tests/test_ntv3_post_representation.py tests/test_register_ntv3_v2_arms.py docs/r55_runbook.md docs/r55_requirements.txt
  [ -f "$OUT/array_cpg_map.parquet" ] || cp data/cpg/registries/array_cpg_map.parquet "$OUT/"                                  # 408,399 CpGs (cpg_idx, chr, pos)
  [ -f "$OUT/hg38.fa.gz" ] || cp data/external/reference/hg38.fa.gz data/external/reference/hg38.fa.fai "$OUT/"     # UCSC hg38, soft-masked (v2_post needs the lowercase)
  H=${HF_HOME:-$HOME/.cache/huggingface}/hub                                            # both checkpoints + remote code, no jax weights
  [ -f "$OUT/hf_models.tar" ] || tar cf "$OUT/hf_models.tar" -C "$H" models--InstaDeepAI--NTv3_pretrained models--InstaDeepAI--NTv3_tracks_1mb
  { echo '#!/bin/bash'; echo 'exec bash "$(dirname "$0")/ntv3v2_bundle.sh" setup "$@"'; } > "$OUT/setup.sh"
  cp scripts/ntv3v2_bundle.sh "$OUT/"
  (cd "$OUT" && sha256sum code.tar.gz array_cpg_map.parquet hg38.fa.gz hg38.fa.fai hf_models.tar > SHA256SUMS)
  git rev-parse HEAD > "$OUT/COMMIT"; du -sh "$OUT"; ls -la "$OUT" ;;
setup)
  B=$(cd "$(dirname "$0")" && pwd); W=${W:-$HOME/ntv3v2_r55}; PY=${PY:-python3}
  (cd "$B" && sha256sum -c SHA256SUMS)
  mkdir -p "$W/data/external/reference" "$W/data/cpg/registries" && tar xzf "$B/code.tar.gz" -C "$W"
  cp "$B/array_cpg_map.parquet" "$W/data/cpg/registries/"; cp "$B/hg38.fa.fai" "$W/data/external/reference/"
  [ -s "$W/data/external/reference/hg38.fa" ] || gunzip -c "$B/hg38.fa.gz" > "$W/data/external/reference/hg38.fa"
  export HF_HOME=${HF_HOME:-$W/hf}; mkdir -p "$HF_HOME/hub"
  [ "${SKIP_MODELS:-0}" = 1 ] || tar xf "$B/hf_models.tar" -C "$HF_HOME/hub"
  if [ "${PIP:-1}" = 1 ]; then
    $PY -m venv "$W/venv" && . "$W/venv/bin/activate" && pip install -q -r "$W/docs/r55_requirements.txt" && pip install -q -e "$W"
    echo "torch: install the wheel that matches this GPU/driver (RTX PRO 5000 / Blackwell needs a cu128 build; 4090/A100/L40S: pip install torch)"
  fi
  cd "$W"; export PYTHONPATH=$W/src HF_HOME
  python -m pytest tests/test_ntv3_post_representation.py -q
  python scripts/build_ntv3_post_embedding.py --variant v2_post --out /tmp/ntv3v2_check.h5 --dry-run
  echo "setup ok in $W. Next: docs/r55_runbook.md step 1 (HF_HOME=$HF_HOME PYTHONPATH=$W/src)" ;;
*) echo "usage: $0 build|setup"; exit 2 ;;
esac
