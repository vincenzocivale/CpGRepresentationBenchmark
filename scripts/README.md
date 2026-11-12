# scripts/ index

Index only: nothing here was moved or renamed. **Do not move or rename any script**: EXP notes, recorded commands and the
manuscript sync cite the current paths (`scripts/<name>.py`, `scripts/hal/<name>.py`). Run from the repo root.
Descriptions are taken from each module's docstring; open the file for usage and arguments.

## Paper-critical entry points
- `scripts/hal/gse90496_contrasts.py`: GSE90496 paired contrasts and bootstrap intervals from saved predictions (R7).
- `scripts/hal/knn_test_summary.py`: patient-kNN baseline on the TEST patients (R9); `scripts/hal/knn_blend.py` (R14) asks whether a representation adds anything beyond kNN.
- `scripts/hal/controls_test_eval.py`: one-shot TEST evaluation of the finished controls (constant, lookup, Gaussian, dimension controls) (R15).
- `scripts/error_anatomy_genomic.py`: genomic anatomy of the imputation advantage on the saved TEST predictions.
- `scripts/controls_bootstrap.py`: bootstrap intervals for the dimension and locus-identity controls.
- `scripts/make_paper_figures.py`: main-text figures from frozen CSVs under `outputs/` (writes `paper/figures/`); `scripts/make_figures.py` is the earlier figure script.
- `scripts/hal/state_info_common.py`, `state_info_cohort.py`, `r18_*`, `r19_*`, `r25_*`, `r26_*`, `r27_*`, `r31_*`, `r32_*`, `r33_*`: state-information analyses (see below). Running now: do not edit.

## Embedding-store builders (`build_*`)
One script per representation, writing a locus store under `data/cache/representations/`:
`build_alphagenome_embedding`, `build_alphagenome_functional`, `build_borzoi_embedding`, `build_cpgpt_embedding`,
`build_deepcpg_embedding`, `build_enformer_embedding`, `build_enformer_latent_union`, `build_ntv3_post_embedding`,
`build_sei_embedding`, `build_functional_pca_embedding` (PCA/SVD of the ENCODE annotation store),
`build_regulatory_embeddings`, `build_posthoc_regulatory_dimcontrol`, `build_b1b2_stores` (baselines).
Other `build_*`: `build_ewas_atlas_sets`, `build_ewas_catalog_sets`, `build_phastcons_coefficients` (known-set files for bio-validation),
`build_bioval_v2_covariates`, `build_external_freeze_manifest`, `build_test_confirmation_v2_freeze`.
Helpers: `register_posthoc_dimcontrol_arm`, `make_*configs*` / `_gen_ntv3_configs` / `gen_sei_configs` (config generators for `configs/experiments/*`).

## Experiment runners (`run_*`)
- Masking-reconstruction benchmark: `run_masking_benchmark.py` (one config), `run_masking_benchmark_all.py` (all of `configs/experiments/masking/`).
- Confirmation and external: `run_test_confirmation_v2` (one-shot TCGA TEST), `run_external_confirmation`, `run_external_transfer` (GSE40279), `run_regulatory_confirm`, `posthoc_external_*` (post-hoc GSE40279 arms).
- Controls and decompositions: `run_b1b2_arm` / `run_b1b2_queue` (B1/B2 baselines), `run_knn_imputation_baseline`, `run_locus_oracle`, `run_locus_vs_individual`, `run_genomic_stratified`, `run_mean_beta_decodability`, `run_genomic_context_decodability`.
- Downstream: `run_b8_downstream` (clock and age-EWAS recovery); `scripts/downstream_cls/` (sample-level classification tasks, own README).
- CPU drivers: `run_cpu_experiments_overnight`, `run_cpu_experiments_followup`, `run_ntv3_cpu_sequence`.
- Queue runners: `run_gpu_queue` (one GPU run at a time), `run_hal_queue` (local hal), `run_remote_queue` / `run_remote_queue_host` (remote GPU hosts, driven from hal), `run_dune_queue_retry.sh`, `run_unseen_chr20_22_queue_entries.txt` (entries for the chr20-22 holdout). The job lists they read (`scripts/*queue_jobs*.txt*`) are local files, git-ignored.

## Analyses and audits (`analyze_*`, `audit_*`, `verify_*`, `make_*report*`)
- `analyze_external_confirmation`, `analyze_posthoc_external_validation`, `analyze_reconstruction_phase1`, `analyze_regulatory_confirm`, `analyze_regulatory_family_screen`, `analyze_test_confirmation_v2`: protocol-specific analyses of finished runs (validation-only unless the name says test).
- `audit_enformer_coordinates`, `audit_ntv3_post_coordinates`, `audit_representation_store`, `audit_regulatory_feature_sets`, `audit_external_pretest`: read-only fairness and coordinate audits.
- `verify_external_freeze`, `verify_frozen_candidate`: recompute hashes of a freeze manifest.
- `a4_cohort_diagnostics`, `sei_native_stats`, `plot_advantage_by_variability`, `make_table1_seed_sd`, `make_b8_figure`, `make_external_final_report`, `summarize_b1b2`, `summarize_runs`, `validate_feature_store`: small diagnostics, tables and figures.

## B4 (training-objective ablation) and B1/B2 (baselines)
`b4_*` is the pipeline of `docs/B4_TRAINING_OBJECTIVE_ABLATION_PROTOCOL.md`: `b4_build_targets` / `b4_build_seqfeat` (inputs), `b4_level0` (adapters on frozen NTv3-pre),
`b4_train_backbone` -> `b4_extract_backbone` -> `b4_make_configs` -> `b4_run_decoders` (Level 1; `b4_pipeline` chains them), `b4_analyze`.
`*b1b2*` (`make_b1b2_configs`, `build_b1b2_stores`, `run_b1b2_*`, `summarize_b1b2`) are the B1/B2 baseline controls. Enformer ablations: `make_enformer_ablation`, `make_enformer_leace`.

## `scripts/hal/`: paper analyses run on hal (mostly CPU, from saved predictions)
`gse90496_contrasts`, `knn_test_summary`, `knn_blend`, `controls_test_eval`, `external_zeroshot_test`, `external_transfer_probe`, `external_cohort_*` and `external_gse55763_*` (external cohort data and configs),
`prepare_gse55763`, `prepare_gse90496`, `ewas_sensitivity`, `featuregroup_stage1`.
State-information analyses (R25-R27, shared code in `state_info_common.py`): `r25_beyond_composition` (what an embedding holds beyond sequence composition),
`r26_chromatin_decodability` (ENCODE peak decodability), `r26_step2_split` (design only: split an embedding into the part linearly predictable from composition; no training launched),
`r27_same_sequence_different_state` (same sequence, different methylation state).
Added 2026-11-11 (CPU only, smoke-tested, full runs not launched; shared cohort code in `state_info_cohort.py`): `r18_within_type_gain` (skill against a per-CpG x tumour-type prior and an exact between-type / within-type split of the S2F-minus-CpGPT gain),
`r19_covariation_probe` (predict each CpG's loadings on the top-10 patient PCs from the embedding; stability on test patients; vs composition and the R31 trees),
`build_ntv3_layer_embeddings.py` + `hal/r17_layer_probe.py` (R17: NTv3-pre intermediate-layer embeddings for a window-sampled CpG subset, then mean beta / SD / RT R2 per layer vs the last-layer pre and post stores on the same CpGs; builder fp32 reproduces ntv3_pre_latent_native exactly, `--dtype fp16` is 2.6x faster at 0.2-0.4% relative error),
`r31_nonlinear_sequence_baseline` (boosted trees on k-mers vs the embeddings), `r32_per_cpg_link` (per-CpG embedding advantage over composition vs the S2F-minus-CpGPT imputation gain),
`r33_embedding_geometry` (anisotropy, effective rank, CKA, and the R25 probes after centring / top-PC removal / whitening). Each has `--smoke` (planted-signal self-check plus a tiny run under `outputs/paper_state_info_v1/smoke`).

## Subfolders
- `bioval_v2/`: biological-validation v2 (4DN, FANTOM5, Loyfer atlas, replication timing, PMD): `prepare_*`, `freeze_*`, `run_evaluation`, `run_followup`, `run_loyfer_audit`, `make_*report`.
- `ewas_v2/`, `ewas_v3/`: EWAS panels (design, freeze, run, finalize; `ewas_v3/posthoc_*` are the post-hoc arms).
- `cpgpt/`, `deepcpg/`: embedding extraction for those external models (own READMEs).
- `data/`: data-preparation helpers (registries, locus protocols, GSE40279 split, h5 re-keying).
- `followup/`: `exp5_candidate_completion`.
- `regulatory_mechanistic_attribution_v1/`: post-hoc attribution campaign (`run`, `finalize`, `make_report`).
- `downstream_cls/`: sample-level classification harness and per-task prep/report scripts (own README).

## Legacy or unclear (listed, not judged)
`bootstrap_local_data.py`, `gen_sei_configs.py`, `summarize_runs.py`, `validate_feature_store.py` (no docstring; purpose from the name only);
`make_figures.py` (possibly superseded by `make_paper_figures.py`); `run_remote_queue.py` (kingkong-specific; `run_remote_queue_host.py` takes the host as argument);
`posthoc_external_freeze_alphagenome.py` / `posthoc_external_test_alphagenome.py` (post-hoc AlphaGenome, see branch `posthoc-alphagenome`).
