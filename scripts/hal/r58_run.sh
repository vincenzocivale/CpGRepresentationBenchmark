#!/bin/bash
# R58 hal steps (CPU only; hal GPU is forbidden). usage: bash scripts/hal/r58_run.sh <step>     R58_DRY=1 prints the commands only.
# steps: pull_epic pull_layers cptac layer_probe push_eval_inputs pull_runs gse_valcheck gse_c_valcheck unseen_probe
set -euo pipefail
R=/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark; cd $R
PY=~/miniconda3/envs/cpg-repr-benchmark/bin/python
export PYTHONPATH=$R/src:$R/scripts/hal STATE_INFO_OUT=outputs/paper_state_info_v1/r58 COMP_FEATURES=c1370
PRE="nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
D=/raid/DATASETS/cpg-representation-paper; E=$D/eval
run(){ echo "+ $*"; [ "${R58_DRY:-0}" = 1 ] || "$@"; }
same_sha(){ [ "${R58_DRY:-0}" = 1 ] && return 0; [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$(ssh dune sha256sum "$2" | cut -d' ' -f1)" ] || { echo "SHA MISMATCH $1"; exit 1; }; }
case "$1" in
  pull_epic)   # dune -> hal (hal reaches dune; dune cannot reach hal)
    run mkdir -p data/derived/r58_emb
    for a in pre post; do run rsync -a --partial dune:$D/work/data/cache/representations/r58/ntv3_v2_$a.h5 dune:$D/work/data/cache/representations/r58/ntv3_v2_$a.h5.json data/derived/r58_emb/
      same_sha data/derived/r58_emb/ntv3_v2_$a.h5 $D/work/data/cache/representations/r58/ntv3_v2_$a.h5; done ;;
  pull_layers)
    run mkdir -p data/cache/representations/ntv3_v2_pre_layers
    run rsync -a --partial dune:$D/work/data/cache/representations/r58/ntv3_v2_pre_layers_all.h5 data/cache/representations/ntv3_v2_pre_layers/
    same_sha data/cache/representations/ntv3_v2_pre_layers/ntv3_v2_pre_layers_all.h5 $D/work/data/cache/representations/r58/ntv3_v2_pre_layers_all.h5 ;;
  cptac)       # R45/R56 protocol, seed 17; stops (exit 1) if the 5,000-control acceptance fails
    W=scripts/hal/r58_cptac_v2.py; O=outputs/paper_r58_cptac_v1
    run $PRE $PY -u $W link
    run $PRE $PY -u $W check-tcga --device cpu
    run $PRE $PY -u $W accept --device cpu
    [ "${R58_DRY:-0}" = 1 ] || $PY -c "import pandas as pd,glob,sys; d=pd.concat(pd.read_csv(f) for f in glob.glob('$O/acceptance*.csv')); print(d[['arm','cos_min','probe_r_meanbeta_stored_vs_new','min_r_pred_over_seeds','accepted']]); sys.exit(0 if d.accepted.all() else 1)"
    run $PRE $PY -u $W probe
    run $PRE $PY -u $W infer --device cpu
    run $PRE $PY -u $W analyze --arms ntv3_v2_pre ntv3_v2_post ntv3_pre_latent_native ntv3_post_latent_native cpgpt_large_locus alphagenome_locus enformer_latent_native sei_latent_native deepcpg_dna_locus caduceus_ph_locus ;;
  layer_probe) # R48 protocol (mean beta, SD), same 51,016 CpGs; refs = the 2026 last-layer stores
    run $PRE $PY -u scripts/hal/r17_layer_probe.py --layers-h5 data/cache/representations/ntv3_v2_pre_layers/ntv3_v2_pre_layers_all.h5 --targets mean_beta,sd_beta --out-name r17_v2 \
        --ref-pre ntv3_v2_pre --ref-post ntv3_v2_post --r25-dir outputs/paper_state_info_v1/r55/r25_c1370 ;;
  push_eval_inputs)  # hal -> dune eval/ : stores, configs, GSE90496 data (4.1 GB)
    run ssh dune "mkdir -p $E/data/cache/representations/b1b2 $E/data/cache/representations/state_split $E/data/processed $E/configs/experiments/state_split"
    run rsync -a data/cache/representations/b1b2/b2_ntv3_v2_pre_pca128.h5 data/cache/representations/b1b2/b2_ntv3_v2_post_pca128.h5 dune:$E/data/cache/representations/b1b2/
    run rsync -a data/cache/representations/state_split/s2_ntv3_v2_post_enc128.h5 data/cache/representations/state_split/s2_ntv3_v2_post_orth128.h5 dune:$E/data/cache/representations/state_split/
    run rsync -a configs/experiments/r58_b2 configs/experiments/r58_gse90496 dune:$E/configs/experiments/
    run rsync -a configs/experiments/state_split/s2_ntv3_v2_post_enc128__seed17.yaml configs/experiments/state_split/s2_ntv3_v2_post_orth128__seed17.yaml dune:$E/configs/experiments/state_split/
    run rsync -a --partial data/processed/GSE90496_external dune:$E/data/processed/ ;;
  pull_runs)   # dune eval/outputs -> hal (new run dirs only)
    for d in r58_controls state_split r58_gse90496_v1; do run mkdir -p outputs/$d; run rsync -a --ignore-existing dune:$E/outputs/$d/ outputs/$d/; done ;;
  gse_valcheck)   run $PRE $PY -u scripts/hal/r58_gse90496_v2.py infer --device cpu --split validation ;;
  gse_c_valcheck) run $PRE $PY -u scripts/hal/r58_gse90496_v2.py infer-c --device cpu --split validation ;;
  unseen_probe)   run $PRE $PY -u scripts/hal/r58_unseen_probe_prior.py ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
