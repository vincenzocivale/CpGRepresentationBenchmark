#!/bin/bash
# R58 hal steps (CPU only; hal GPU is forbidden). usage: bash scripts/hal/r58_run.sh <step>     R58_DRY=1 prints the commands only.
# steps: pull_epic pull_layers cptac layer_probe push_eval_inputs pull_runs gse_valcheck gse_c_valcheck unseen_probe
#   paper coverage (docs/r58_runbook.md): dirs r31 fig2 pairs r50 r51 r33 r32 bioval bioval_pairs gcd mbd test_contrasts anatomy recon_gain controls_boot push_controls_test_code pull_controls_test controls_test_collect fig4 types ewas_meta
set -euo pipefail
{  # whole body in one compound command: bash parses it fully before running, so editing this file during a run cannot corrupt it
R=/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark; cd $R
PY=~/miniconda3/envs/cpg-repr-benchmark/bin/python
export PYTHONPATH=$R/src:$R/scripts/hal STATE_INFO_OUT=outputs/paper_state_info_v1/r58 COMP_FEATURES=c1370
PRE="nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
D=/raid/DATASETS/cpg-representation-paper; E=$D/eval
O=outputs/paper_state_info_v1; O58=$O/r58; N26="ntv3_v2_pre ntv3_v2_post"
PANEL51="composition regulatory_raw2492 cpgpt_large_locus deepcpg_dna_locus caduceus_ph_locus enformer_latent_native sei_latent_native alphagenome_locus $N26"
PANEL33="regulatory_raw2492 regulatory_histone_dnase_v1 cpgpt_large_locus deepcpg_dna_locus enformer_latent_native sei_latent_native alphagenome_locus $N26"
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
  dirs)        # inputs of the R-series runs with the 2026 arms: read-only links into the 2025 / R55 folders (nothing is written there)
    run mkdir -p $O58/r31 $O58/logs $O58/r33_c1370
    run ln -sfn ../../r31/trees $O58/r31/trees; run ln -sfn ../../r31/composition_k5_n408399.npy $O58/r31/composition_k5_n408399.npy
    for d in r25_c1370 r19_c1370 r27_c1370 r40_c1370 r44_c1370; do run ln -sfn ../r55/$d $O58/$d; done
    # r41: the R55 files plus the 2025 decile edges (bins_v2.csv, arm-independent) read by fig2a_density
    run rm -f $O58/r41_c1370; run mkdir -p $O58/r41_c1370; for f in $O/r55/r41_c1370/*; do run ln -sfn $PWD/$f $O58/r41_c1370/$(basename $f); done; run ln -sfn $PWD/$O/r41_c1370/bins_v2.csv $O58/r41_c1370/bins_v2.csv
    for s in type purity; do run mkdir -p $O58/r51_c1370/$s
      for f in targets.npz axes.csv cohort.json baseline.npz reps_baseline.npz; do run ln -sfn $PWD/$O/r51_c1370/$s/$f $O58/r51_c1370/$s/$f; done
      for a in $PANEL51; do case $a in ntv3_v2_*) ;; *) run ln -sfn $PWD/$O/r51_c1370/$s/arm_$a.csv $O58/r51_c1370/$s/arm_$a.csv; run ln -sfn $PWD/$O/r51_c1370/$s/reps_$a.npz $O58/r51_c1370/$s/reps_$a.npz;; esac; done; done
    run ln -sfn ../r19 $O58/r19; run ln -sfn ../r35 $O58/r35  # read-only inputs of fig4 (loadings, scores)
    for a in $PANEL33; do case $a in ntv3_v2_*) ;; *) run ln -sfn $PWD/$O/r33/arm_$a.csv $O58/r33_c1370/arm_$a.csv;; esac; done ;;
  r31)         # R31 trees stacked with the 2026 embeddings (trees and their cache are the 2025 ones: identical baseline)
    run $PRE $PY -u scripts/hal/r31_nonlinear_sequence_baseline.py --kmax 5 --arms $N26 ;;
  fig2)        # Fig. 2a (embedding minus trees), 2b (SD increment minus composition) deltas and the density panels; after r31
    run $PRE $PY -u scripts/hal/fig2_deltas.py $N26
    run $PRE $PY -u scripts/hal/fig2a_density.py ;;
  pairs)       # Fig. 3d pair differences and the Fig. 1a AluY example columns for the 2026 arms
    run $PRE $PY -u scripts/hal/r27_pair_differences.py
    run $PRE $PY -u scripts/hal/r27_alu_example.py ;;
  r50)         run $PRE $PY -u scripts/hal/r50_matching_stringency.py ;;
  r51)         # purity axes: type and purity schemes for the 2026 arms, then the summary on the 10-arm 2026 panel
    for s in type purity; do run $PRE $PY -u scripts/hal/r51_purity_axes.py --scheme $s --arms $PANEL51; done
    run $PRE $PY -u scripts/hal/r51_purity_axes.py --summary --arms $PANEL51 ;;
  r33)         run $PRE $PY -u scripts/hal/r33_embedding_geometry.py --arms $PANEL33 ;;
  r32)         run $PRE $PY -u scripts/hal/r32_per_cpg_link.py --v2 ;;
  bioval)      # bioval-v2 endpoints (FANTOM5 membership, Micro-C H1 contacts, replication timing) as the 2025 post-hoc arms; new arm folders in the shared post-hoc root
    for a in $N26; do run env PYTHONPATH=$R/src $PRE $PY -u scripts/bioval_v2/run_evaluation.py --arm $a --out-root outputs/bioval_v2_posthoc_foundation --threads 4 \
        --endpoint fantom5_membership --endpoint microc_H1_intra10kb --endpoint rt_consensus; done ;;
  bioval_pairs) # all-pair contrasts of the three endpoints: the 2025 panel must reproduce the paper table (reference copy in docs/r58_ref)
    run env PYTHONPATH=$R/src $PY scripts/hal/r58_bioval_pairs.py --panel 2025 --check docs/r58_ref/bioval_all_pair_contrasts.csv
    run env PYTHONPATH=$R/src $PY scripts/hal/r58_bioval_pairs.py --panel 2026
    run env PYTHONPATH=$R/src $PY scripts/hal/r58_bioval_pairs.py --panel both ;;
  gcd)         # genomic-context decodability (CpG context, gene region, TSS distance): new folder; the 2025 oof files are linked in so the analysis covers both generations
    G=outputs/r58_genomic_context_v1; run mkdir -p $G/oof; for f in outputs/genomic_context_decodability_v1/oof/*; do run ln -sfn $PWD/$f $G/oof/$(basename $f); done
    for a in $N26; do run env GCD_OUT=$G $PRE $PY -u scripts/run_genomic_context_decodability.py fit --arm $a; done
    run env GCD_OUT=$G $PRE $PY -u scripts/run_genomic_context_decodability.py analyze ;;
  mbd)         # mean-beta decodability at full width (tab_probes): new folder with the 2025 results linked in
    M=outputs/r58_mean_beta_v1; run mkdir -p $M
    for f in outputs/mean_beta_decodability_v1/target_train_mean_beta.npz outputs/mean_beta_decodability_v1/oof_*.npz outputs/mean_beta_decodability_v1/result_*.json; do run ln -sfn $PWD/$f $M/$(basename $f); done
    for a in $N26; do run env MBD_OUT=$M $PRE $PY -u scripts/run_mean_beta_decodability.py fit --arm $a; done
    run env MBD_OUT=$M $PRE $PY -u scripts/run_mean_beta_decodability.py analyze ;;
  test_contrasts) # paired MSE contrasts of the 2026 readers on the SAVED R55 test predictions (no new test read): vs CpGPT / DeepCpG / measured chromatin / 2025 arms
    run env PYTHONPATH=$R/src:$R/scripts:$R/scripts/hal $PRE $PY -u scripts/hal/r58_test_contrasts.py ;;
  anatomy)     # error anatomy (variability deciles, beta bins, island context, reliability, tails, per-sample) of the 2026 readers on the saved test predictions
    run env PYTHONPATH=$R/src $PRE $PY -u scripts/hal/r58_error_anatomy.py ;;
  recon_gain)  # locus oracle (share of the gain that is patient-specific), advantage by variability decile and genomic strata with NTv3 2026 (validation predictions, seed 17 for every arm); new folders
    run mkdir -p outputs/r58_recon_gain_strata; run ln -sfn $PWD/outputs/genomic_stratified/train_locus_var.npz outputs/r58_recon_gain_strata/train_locus_var.npz
    for s in run_locus_oracle plot_advantage_by_variability run_genomic_stratified; do run env R58_NTV3_2026=1 $PRE $PY -u scripts/$s.py; done ;;
  controls_boot) # validation skill of the PCA-128 controls with CIs, NTv3 2026 panel (after pull_runs; paired on identical entries, checked inside)
    run $PRE $PY -u scripts/controls_bootstrap.py --out-dir outputs/r58_controls_bootstrap_v1 --v2 ;;
  push_controls_test_code)  # the gated TEST-read clone (freeze + evaluate) runs where the runs are: dune eval/
    run rsync -a scripts/hal/r58_controls_test_eval.py dune:$E/scripts/hal/
    run rsync -a src/cpg_repr_benchmark/experiments/r58_controls_gate.py dune:$E/src/cpg_repr_benchmark/experiments/ ;;
  pull_controls_test)       # after `run_r58.sh controls_test` on dune: the test evaluation dirs and the final manifest
    run rsync -a dune:$E/outputs/r58_controls/runs/ outputs/r58_controls/runs/
    run rsync -a dune:$E/configs/experiments/test_r58_controls_v1 configs/experiments/ ;;
  controls_test_collect)    # test summaries of the two runs in the layout of data_bench/controls/test_summaries.json ({path, summary}; mask 0.50 = summary["evaluation"]["seen"]["mask_0.50"])
    run $PY -c "import glob,json; fs=sorted(glob.glob('outputs/r58_controls/runs/masking/tcga_array_genomewide/*/native_frozen/seed_17/*/evaluation/test/summary.json')); assert len(fs)==2, fs; json.dump([{'path':f,'summary':json.load(open(f))} for f in fs], open('outputs/r58_controls/test_summaries.json','w')); print('wrote outputs/r58_controls/test_summaries.json', len(fs))" ;;
  fig4)        # Fig. 4 example axes: out-of-fold loading predictions of the 2026 arms (same 20,000-CpG subsample); merge with the 2025 file by cpg_idx and axis
    run env R58_NTV3_2026=1 $PRE $PY -u scripts/hal/fig4_exports.py ;;
  types)       # per-type skill and S2F-mean (2026) minus k-mer / Caduceus / CpGPT; the published 2025 group must reproduce the stored tables (docs/r58_ref)
    run $PY scripts/hal/r58_type_deltas.py --s2f 2025 --check docs/r58_ref
    run $PY scripts/hal/r58_type_deltas.py --s2f 2026 ;;
  ewas_meta)   # EWAS cross-study tables (DL + Hartung-Knapp meta-analysis, Friedman/Nemenyi, sensitivity planes) for 2026 and both releases; needs the v2 EWAS runs (tmux r58-ewas-pre/post) to be finished
    for a in $N26; do for f in ewas_v3_posthoc_foundation/$a/posthoc_paired_contrasts.csv ewas_v3_posthoc_sensitivity/$a/posthoc_paired_contrasts__sensitivity-main.csv ewas_v3_posthoc_sensitivity/$a/posthoc_paired_contrasts__primary-genomic_context_s1.csv; do
      [ "${R58_DRY:-0}" = 1 ] || [ -s outputs/$f ] || { echo "missing outputs/$f: the v2 EWAS runs are not finished"; exit 1; }; done; done
    run $PY scripts/hal/r58_ewas_meta.py --check docs/r58_ref
    run $PY scripts/hal/r58_ewas_meta.py --build 2025; run $PY scripts/hal/r58_ewas_meta.py --build 2026; run $PY scripts/hal/r58_ewas_meta.py --build both ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
}; exit $?
