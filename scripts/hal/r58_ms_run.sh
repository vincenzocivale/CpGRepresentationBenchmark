#!/bin/bash
# R58 multi-seed hal steps (CPU only; hal GPU is forbidden). usage: bash scripts/hal/r58_ms_run.sh <step>     R58_DRY=1 prints the commands only.
# Seeds of the NTv3 2026 arms = seeds of the 2025 arms in each analysis (Vincenzo 2026-12-14): see docs/r58_runbook.md, section "Multi-seed".
# steps: configs push_ms pull_ms val_ms unseen_val | GATED (R58_TEST_OK): pull_ms_test unseen_test gse_ms | ms_tables cptac_ms
set -euo pipefail
{  # whole body in one compound command: bash parses it fully before running, so editing this file during a run cannot corrupt it
R=/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark; cd $R
PY=~/miniconda3/envs/cpg-repr-benchmark/bin/python
export PYTHONPATH=$R/src:$R/scripts:$R/scripts/hal COMP_FEATURES=c1370
PRE="nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
D=/raid/DATASETS/cpg-representation-paper; E=$D/eval
O58=outputs/paper_state_info_v1/r58_ms; T=outputs/ntv3_v2; B=benchmark/masking/tcga_array_genomewide
RUNS="masking/ntv3_v2_pre/seed_42 masking/ntv3_v2_pre/seed_97 masking/ntv3_v2_post/seed_42 masking/ntv3_v2_post/seed_97 unseen_chr20_22/ntv3_v2_pre/seed_42 unseen_chr20_22/ntv3_v2_pre/seed_97"
run(){ echo "+ $*"; [ "${R58_DRY:-0}" = 1 ] || "$@"; }
need_ok(){ [ "${R58_DRY:-0}" = 1 ] || : "${R58_TEST_OK:?TEST read: set R58_TEST_OK only with the authorisation recorded in the mission (Vincenzo 2026-12-14 multi-seed)}"; }
case "$1" in
  configs)     run $PY scripts/hal/r58_ms_make_configs.py ;;
  push_ms)     # configs of the six trainings + the gated test-read code -> dune eval/
    run ssh dune "mkdir -p $E/configs/experiments $E/scripts/hal $E/src/cpg_repr_benchmark/experiments"
    run rsync -a configs/experiments/r58_ms dune:$E/configs/experiments/
    run rsync -a scripts/hal/r58_ms_test_eval.py dune:$E/scripts/hal/
    run rsync -a src/cpg_repr_benchmark/experiments/r58_ms_gate.py dune:$E/src/cpg_repr_benchmark/experiments/ ;;
  pull_ms)     # finished run dirs of seeds 42/97 dune -> hal, same relative paths (new dirs only)
    for r in $RUNS; do f=${r%%/*}; rest=${r#*/}; rel=$T/$f/$B/${rest%%/*}/native_frozen/${rest#*/}
      run mkdir -p $rel; run rsync -a --ignore-existing dune:$E/$rel/ $rel/; done ;;
  val_ms)      # validation summary per run; exits 1 if a new seed is > 5% from seed 17 or has not 120 epochs
    run $PY scripts/hal/r58_ms_validation.py ;;
  unseen_val)  # held-out chr20-22, validation patients: probe-prior / oracle rows of NTv3-pre-2026 seeds 42/97 (probe cache per seed) + stacked tables in a NEW folder
    for s in 42 97; do run $PRE $PY -u scripts/hal/r58_unseen_probe_prior.py --arms ntv3_v2_pre --seed $s; done
    run env UNSEEN_OUT=$T/unseen_chr20_22 UNSEEN_WRITE=$T/unseen_chr20_22_ms $PY scripts/hal/unseen_loci_summary.py ;;
  pull_ms_test) # after `run_r58_ms.sh test` on dune: the test evaluation dirs of the four main runs + the final freeze manifest
    for r in masking/ntv3_v2_pre/seed_42 masking/ntv3_v2_pre/seed_97 masking/ntv3_v2_post/seed_42 masking/ntv3_v2_post/seed_97; do f=${r%%/*}; rest=${r#*/}; rel=$T/$f/$B/${rest%%/*}/native_frozen/${rest#*/}
      run rsync -a dune:$E/$rel/ $rel/; done
    run rsync -a dune:$E/configs/experiments/test_ntv3_v2_ms_v1 configs/experiments/ ;;
  unseen_test) # GATED: held-out TEST rows (global / probe / oracle prior) of NTv3-pre-2026 seeds 42/97; refuses to overwrite
    need_ok; run env R58_MS=1 $PRE $PY -u scripts/hal/r58_unseen_test_probe.py --view test --arms ntv3_v2_pre --seeds 42 97 ;;
  ms_tables)   # everything derived from the saved TCGA test / validation predictions at seeds 17/42/97 (no model run); new *_ms folders
    export R58_MS=1 STATE_INFO_OUT=$O58
    run $PRE $PY -u scripts/hal/r55_ntv3v2_test_tables.py
    run $PRE $PY -u scripts/hal/r58_test_contrasts.py
    run $PRE $PY -u scripts/hal/r58_type_deltas.py --s2f 2026
    run $PRE $PY -u scripts/hal/r58_error_anatomy.py
    run $PRE $PY -u scripts/error_anatomy_genomic.py --v2 --out outputs/paper_error_anatomy_r58_ntv3v2026_ms
    run mkdir -p $O58/r18; run ln -sfn $PWD/outputs/paper_state_info_v1/r18/type_prior.npz $O58/r18/type_prior.npz
    run $PRE $PY -u scripts/hal/r18_within_type_gain.py --v2
    run mkdir -p outputs/r58_recon_gain_strata_ms; run ln -sfn $PWD/outputs/genomic_stratified/train_locus_var.npz outputs/r58_recon_gain_strata_ms/train_locus_var.npz
    for s in run_locus_oracle plot_advantage_by_variability run_genomic_stratified; do run env R58_NTV3_2026=1 $PRE $PY -u scripts/$s.py; done ;;
  cptac_ms)    # frozen TCGA readers of seeds 42/97 on the CPTAC EPIC-only CpGs (no TCGA test patient read); the seed-17 probe and deltas are linked, never recomputed
    export R58_MS=1; W=scripts/hal/r58_cptac_v2.py; O=outputs/paper_r58_cptac_v1_ms
    run $PRE $PY -u $W link
    run $PRE $PY -u $W accept --device cpu
    [ "${R58_DRY:-0}" = 1 ] || $PY -c "import pandas as pd,sys; d=pd.read_csv('$O/acceptance.csv'); print(d[['arm','cos_min','probe_r_meanbeta_stored_vs_new','min_r_pred_over_seeds','accepted']]); sys.exit(0 if d.accepted.all() else 1)"
    run $PRE $PY -u $W infer --device cpu
    run $PRE $PY -u $W analyze --arms ntv3_v2_pre ntv3_v2_post ntv3_pre_latent_native ntv3_post_latent_native cpgpt_large_locus alphagenome_locus enformer_latent_native sei_latent_native deepcpg_dna_locus caduceus_ph_locus ;;
  gse_ms)      # GATED: GSE90496 regimes A/B of the frozen readers of seeds 42/97 (280 TEST samples, one pass per seed), then the multi-seed summary (A/B at 17/42/97, C seed 17 as 2025)
    need_ok; export R58_MS=1
    run $PRE $PY -u scripts/hal/r58_gse90496_v2.py infer --split test --device cpu --seeds 42 97
    run $PRE $PY -u scripts/hal/r58_gse90496_v2.py analyze ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
}; exit $?
