# R58 runbook: NTv3 2026 (ntv3_v2_pre / ntv3_v2_post) in the remaining paper analyses

Mission: vault `research/writing/cpg-representation-paper/missions/2026-12-13-ntv3-2026-main.md`. Arms = the R55 stores (`docs/r55_runbook.md`). Rules: seed 17 only; composition rows c1370;
2025 results and folders never touched (every output goes to a new `r58*` / `*_v2*` folder); hal = CPU only (nice -n 19, 4 threads); GPU work on **dune GPU 2 (L40S 46 GB), chosen by Vincenzo 2026-12-13**;
TEST reads only behind the gates below (each refuses to run without `R58_TEST_OK="<who/when authorised>"`, which is set only after Vincenzo's explicit ok). hal reaches dune (`ssh dune`, rsync); dune cannot reach hal.
Helper scripts: hal `scripts/hal/r58_run.sh <step>` (R58_DRY=1 prints the commands), dune `/raid/DATASETS/cpg-representation-paper/run_r58.sh <step>` (guard: waits until GPU 2 has no process and <= 1 GB used; env.sh's GPU 0 is overridden).
hal repo = `/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark`, branch `mission/state-info-analyses`; `PY=~/miniconda3/envs/cpg-repr-benchmark/bin/python`, `PYTHONPATH=$PWD/src:$PWD/scripts/hal`.

## Inventory (what is needed, where it runs, what is verified)
| # | Item | Script (new = r58_*) | Where | Cost | Output folder | Status 2026-12-13 |
|---|---|---|---|---|---|---|
| 1a | EPIC loci extraction (65,000 loci = 5,515 windows per arm, bf16) | `build_ntv3_post_embedding.py --registry data/derived/r45_loci/r45_loci_all.parquet` (unchanged) via `run_r58.sh epic_pre/epic_post` | dune GPU 2 | peak 29.8 GB (measured on the L40S, 3-window smoke, 0 motif mismatches); ~2.5-2.7 s/window => 3.8-4.1 h per arm (A100 2.0 s: 3.1 h) | dune `work/data/cache/representations/r58/ntv3_v2_{pre,post}.h5` -> hal `data/derived/r58_emb/` | smoke passed (pre and post), `--dry-run` = 5,515 windows / 111 shards |
| 1b | frozen TCGA readers on CPTAC EPIC-only CpGs: check-tcga, accept (5,000 controls vs the R55 stores), probe, infer, analyze (MSE + CI, skill, per-CpG r, per tissue, contrasts vs CpGPT and 2025) | `r58_cptac_v2.py` (wrapper of `r45_cptac_eval.py`, + `PAIRS_EXTRA` hook) | hal CPU | ~1 h (infer 2.5 min per arm on CPU measured) | `outputs/paper_r58_cptac_v1/` | check-tcga on the real readers: max abs diff 1e-6 (40 val patients); whole chain run on dummy stores (wiring only) |
| 2 | chromatin split of NTv3-post 2026 (enc128, orth128; full PCA-128 = item 5) | `r26_step2_split.py --arm ntv3_v2_post` (unchanged) | stores built on hal CPU (done); 2 trainings on GPU | training ~2.5-3 h each (A100 figure from EXP-013; L40S unmeasured) | `outputs/state_split/runs` (new run names `s2_ntv3_v2_post_*`) | stores built (held-out R2 of the embedding from ENCODE chromatin, predictable fraction 0.774, log `logs_r58/split_ntv3_v2_post.log`); both configs `--dry-run` OK |
| 3 | EWAS: ewas_v3 main panel (13 tasks, AUROC + paired contrasts) and the three sensitivity planes | `ewas_v3/posthoc_foundation.py --arm`, `hal/ewas_sensitivity.py --arm` (registry list now includes `ntv3_v2_arms.yaml`) | hal CPU | main ~minutes per arm (4 s per task, lung 40 s); sensitivity = 39 endpoints per arm (the 2025 NTv3-post run took ~1 day) | `outputs/ewas_v3_posthoc_foundation/ntv3_v2_*`, `outputs/ewas_v3_posthoc_sensitivity/ntv3_v2_*` | running (tmux r58-ewas-pre / r58-ewas-post, main then sensitivity). The R25 EWAS-trait probes (`ewas:*` rows) already exist in r55/r25_c1370 |
| 4 | GSE90496: regimes A and B (frozen TCGA readers, TCGA prior / CNS prior), C (readers retrained in GSE90496), contrasts | `r58_gse90496_v2.py configs|infer|infer-c|analyze` | A/B/C inference + analysis hal CPU (~10 min per arm and prior); retraining GPU (2 x ~2 h, 120 epochs, as the 2025 runs 1.9 h on an A100) | `outputs/r58_gse90496_v1/` | CNS configs `--dry-run` OK (380,987 loci, 2,241/280/280 patients); `infer --split validation` run as a wiring check; TEST A/B/C **gated** |
| 5 | PCA-128 controls | `r58_make_controls.py stores|configs` (cmd_proj of `build_b1b2_stores.py` with the 2026 stores added) | stores hal CPU (done, 15 min); 2 trainings GPU | ~2.5-3 h each | `data/cache/representations/b1b2/b2_ntv3_v2_*_pca128.h5`, runs in `outputs/r58_controls/runs` | stores built, configs `--dry-run` OK. Validation only (a TEST read of the controls would need a freeze like R15 `controls_test_eval.py`: not prepared) |
| 6a | genomic strata (PMD, RT, TSS, density, GC, probe type, context x variability) of the 2026 test predictions, seed 17 for every arm | `error_anatomy_genomic.py --v2` (new flag, default behaviour unchanged) | hal CPU, 30 s | - | `outputs/paper_error_anatomy_r58_ntv3v2026/` | **done** (real result; reads the saved R55 test predictions, no new test read) |
| 6b | per-tumour-type rows: skill per type exists (R55 `error_by_type.csv`); type-prior skill and gain split (R18) | `r18_within_type_gain.py --v2` + `state_info_cohort.load_test_predictions` knows the v2 manifest | hal CPU, 10 s | - | `outputs/paper_state_info_v1/r58/r18/` | **done** (type prior reused from the v1 cache by symlink) |
| 7 | layer sweep of NTv3-pre 2026: all 22 layers (tf0..tf14, dc1..dc7) at the 51,016 CpGs of the 2025 sweep (same CpG list, 3,085 windows) | `build_ntv3_v2_layer_embeddings.py` (new, hooks on mha_blocks / final_norm / decoder_blocks) + `r17_layer_probe.py` (new `--ref-pre/--ref-post/--r25-dir/--name-prefix`) | extraction dune GPU 2; probes hal CPU | extraction 3,085 x 2.7 s = 2.3 h, peak 29.8 GB; store ~4.2 GB; probes ~1-3 h | `data/cache/representations/ntv3_v2_pre_layers/`, `outputs/paper_state_info_v1/r58/r17_v2/` | smoke 4 windows on dune GPU 2 (dc7 vs the v2_pre store: min cosine 0.99959) and 1 window on hal CPU fp32 (0.99983); probe wiring run in --smoke on the 2025 layer store |
| 8a | held-out chr20-22 probe-prior and oracle rows, VALIDATION | `r58_unseen_probe_prior.py` (wrapper of `r10_probe_prior_eval.py`) | hal CPU | minutes | `outputs/ntv3_v2/unseen_chr20_22/{probe_prior,summary_probe_prior.csv}` (probe cache `probe_<arm>.npz` = train-only) | see report |
| 8b | same on the TEST patients (global/probe/oracle) | `r58_unseen_test_probe.py` (wrapper of `r42_test_eval.py`) | hal CPU | minutes | `outputs/ntv3_v2/unseen_chr20_22/test_eval_probe_oracle/` | **gated** (second read of the test split of the same readers); `--view validation` dry run available |

Layer definitions (v2 trunk: 7 U-Net levels, 14 transformer blocks width 2048, decoder blocks of width 2048..1024): tf0 = residual stream entering block 1 (128-bp tokens); tfK = after block K (K=1..13);
tf14 = after block 14 and the final RMSNorm (the decoder input); dcK = output of decoder block K at 64>>(K-1) bp per position, widths 2048/1877/1706/1536/1365/1194/1024; dc7 = the final 1-bp embedding (checked against the v2_pre latent store).
The 2025 sweep had 13 transformer outputs (tf0..tf12) and 7 decoder outputs, all 1536-d: the 2026 trunk is deeper and not 1536-d, so layer indices are not comparable one to one (compare relative depth).

## Commands
```
# --- dune GPU 2 (cwd /raid/DATASETS/cpg-representation-paper; venv env/, h5py 3.16) ---
bash run_r58.sh epic_pre ; bash run_r58.sh epic_post ; bash run_r58.sh layers
# --- hal ---
bash scripts/hal/r58_run.sh pull_epic          # dune -> hal, sha256 checked both ends
bash scripts/hal/r58_run.sh cptac              # link, check-tcga, accept (fails if not accepted), probe, infer, analyze
bash scripts/hal/r58_run.sh pull_layers ; bash scripts/hal/r58_run.sh layer_probe
bash scripts/hal/r58_run.sh push_eval_inputs   # stores, configs, GSE90496 data (4.1 GB) -> dune eval/
# trainings on dune GPU 2 (validation view only, 120 epochs, seed 17), cwd eval/:
bash run_r58.sh train r58_b2/b2_ntv3_v2_pre_pca128__seed17.yaml
bash run_r58.sh train r58_b2/b2_ntv3_v2_post_pca128__seed17.yaml
bash run_r58.sh train state_split/s2_ntv3_v2_post_enc128__seed17.yaml
bash run_r58.sh train state_split/s2_ntv3_v2_post_orth128__seed17.yaml
bash run_r58.sh train r58_gse90496/ntv3_v2_pre__seed17.yaml
bash run_r58.sh train r58_gse90496/ntv3_v2_post__seed17.yaml
bash scripts/hal/r58_run.sh pull_runs ; bash scripts/hal/r58_run.sh gse_c_valcheck
# already started on hal (tmux, nice): ewas (r58-ewas-pre/post), unseen_probe (8a), strata/r18 (done)
# --- GATED (needs Vincenzo's ok; export R58_TEST_OK="<who/when>") ---
R58_TEST_OK=... $PY scripts/hal/r58_gse90496_v2.py infer --split test --device cpu      # A and B on the 280 GSE90496 test samples, one pass
R58_TEST_OK=... $PY scripts/hal/r58_gse90496_v2.py infer-c --split test --device cpu    # C, after the retraining
$PY scripts/hal/r58_gse90496_v2.py analyze                                              # summary + contrasts (A, B, C)
R58_TEST_OK=... $PY scripts/hal/r58_unseen_test_probe.py --view test                    # 8b
```
Dependencies: 1b after 1a; layer probe after 7; trainings after `push_eval_inputs`; CNS C after its training; GSE and 8b test items after Vincenzo's ok; 8b after 8a (probe cache).

## Notes and risks
* GPU memory: extraction 29.8 GB peak (L40S 46 GB and A100 40 GB fit, RTX 4090 24 GB does not); evaluation networks and the CNS retraining are small (not measured on this machine; the 2025 runs used a shared A100). Host RAM on dune is tight (39 GB free on 2026-12-13): each training reads a 15 GB TCGA matrix (CNS: 4 GB) into RAM, so only one training at a time.
* Comparators: every 2026 vs 2025 contrast uses the 2025 arm at seed 17 (the 2026 readers have one seed); the published 2025 numbers are 3-seed means.
* CPTAC: the CPTAC prior/eval split and the oracle prior are the 2025 file (`cptac_common.npz`, symlinked, global logit asserted identical), so 2026 and 2025 rows are paired.
* PCA of NTv3-post 2026 has total variance 17.8 against 7,759 for NTv3-pre 2026 (post embedding scale 0.3 vs 21): no effect on the ridge/PCA protocols, but raw-scale comparisons across the two arms are not meaningful.
* Supplementary elements that were not prepared on 2026-12-13 morning (R51, R50, R31, R32, R33, R35 join, genomic context, mean-beta, bioval, controls and split TEST reads, k-mer tables) are covered in the section 'Paper coverage' below.

## Paper coverage (2026-12-13, decision "every experiment of the paper also for NTv3 2026")
Rule: seed 17 only for the 2026 arms (`ntv3_v2_pre`, `ntv3_v2_post`; the 2025 numbers are 3-seed means, so a 2026 vs 2025 contrast uses the 2025 seed-17 run), composition on c1370, new folders only (2025 files untouched), CPU on hal, GPU on dune GPU 2.
Status: **exists** = made before this inventory (R55 / R58 step 1) | **done** = made now, finished | **running** = started now in tmux on hal (`nice -n 19`, 4 threads, logs in `outputs/paper_state_info_v1/r58/logs/`) | **Qn** = in the mission queue | **gated** = TEST read, needs Vincenzo's explicit ok (`R58_TEST_OK`) | **n/a** = the 2025 NTv3 arms have no such row either.
Every new script reproduces the stored 2025 numbers before it is used for 2026 (the "check" column).

| # | Paper item (macros / table / figure) | 2026 equivalent: where, how | Status |
|---|---|---|---|
| 1 | Masking reader TEST: Table 1, `mse*/skill*/macpcc*/tumSkill*`, tab_recon_test, Fig 1b, 3e (1 seed) | `outputs/paper_ntv3v2_test_v1/summary_mask050_test_ntv3v2.csv`, `data_bench/r55/test_summary_*` | exists |
| 2 | Mask sweep 15-90 % (`sweepDrop*`, supplementary sweep figure) | `mask_sweep_seedmean_test_ntv3v2.csv` | exists |
| 3 | Post vs pre contrast (`relNTpostpre*`) | `paired_delta_mse_test_ntv3v2.csv` | exists |
| 4 | Contrasts of each NTv3 arm vs CpGPT, DeepCpG, measured chromatin, and 2026 vs 2025 (tab_recon_test "S2F vs encoder", `relVsENCreg*`, `consRecon*`, recon_test_confirmatory_contrasts) | `scripts/hal/r58_test_contrasts.py` -> `outputs/paper_ntv3v2_test_v1/paired_delta_mse_test_ntv3v2_all.csv` (same bootstrap as r55; post vs pre row reproduced); saved test predictions only | done |
| 5 | Error anatomy: skill by variability decile (`skillDec*`), beta bins, island context, reliability slopes, tails, per-sample | `scripts/hal/r58_error_anatomy.py` (copy of `error_anatomy.py`, arms/manifest/output changed) -> `outputs/paper_error_anatomy_r58_v1/`; per-sample equals r55's to 0.0 | done |
| 6 | Genomic strata (tab_genomic_strata, sfig1_strata, `gen*`) | `error_anatomy_genomic.py --v2` -> `outputs/paper_error_anatomy_r58_ntv3v2026/` | exists |
| 7 | Per-tumour-type skill, Fig 2d, sfig_cancer, `error_by_cancer_type` | skill per type: `r55/test_error_by_type.csv` (+ `data_bench/r55/test_per_sample.csv` for make_tables); S2F-mean(2026) minus CpGPT / k-mer / Caduceus with CIs: `scripts/hal/r58_type_deltas.py` -> `error_by_type_s2f2026_{cpgpt,kmer,caduceus}.csv` (check: 2025 group reproduces data_bench kmer_test and caduceus tables) | exists + running (check) |
| 8 | Type prior R18 (`typeSkill*`, Fig 2e, gain split) | `r18_within_type_gain.py --v2` -> `r58/r18/` | exists |
| 9 | Gain by variability decile, locus oracle, genomic strata of the gain (`relGain*`, `shareGainTopThirty`, `sharePatientSpecific*`, `relStrata*`) | `scripts/{run_locus_oracle,plot_advantage_by_variability,run_genomic_stratified}.py` with `R58_NTV3_2026=1` (validation predictions, seed 17 for every arm, same panel: `scripts/r58_panel.py`) -> `outputs/r58_recon_gain/`, `outputs/r58_recon_gain_strata/` | done |
| 10 | PCA-128 controls, validation (tab_controls, Fig 1d, `pca*/nat*/ctl*`) | trainings Q7, Q8; CIs and contrasts `controls_bootstrap.py --v2` -> `outputs/r58_controls_bootstrap_v1/` | Q7, Q8, Q19 |
| 11 | PCA-128 controls, TEST (Fig 1d test values, `controls/test_summaries.json`) | clone of `controls_test_eval.py` (freeze + one pass): `scripts/hal/r58_controls_test_eval.py`, gate `r58_controls_gate.py`, dune step `run_r58.sh controls_test` | Q21, Q22 gated, Q23 |
| 12 | Level and variability probes, beyond composition, partition (Fig 1e, 2a,b, 3a,b; `level*/var*/beyond*`) | R55 `beyond_composition_*` | exists |
| 13 | Boosted-tree baseline and the embedding increment over trees (Fig 3b, `trees/*`) | `r31_nonlinear_sequence_baseline.py --kmax 5 --arms ntv3_v2_*` -> `r58/r31/` (cached 2025 trees: trees R2 0.666 identical) | done |
| 14 | Fig 2 deltas (embedding minus trees; SD increment minus composition) and density panels | `fig2_deltas.py <arms>`, `fig2a_density.py` -> `r58/fig2_deltas_c1370/`, `r58/fig2a_density_c1370/` | done |
| 15 | Composition-matched pairs (Fig 3d, `matched*`), pair-difference summary | R55 `matched_pairs.csv`; `r27_pair_differences.py` (matched AUROC reproduced) -> `r55/r27_c1370/pair_differences*.csv` | exists + done |
| 16 | Matching stringency (tab_matching_stringency, `matchedPostAdv*`) | `r50_matching_stringency.py` (selfcheck vs R27 at 100 %) -> `r58/r50_c1370/` | done |
| 17 | Layer sweep (Fig 3c, `layer*`) | extraction Q5, probes Q13 (`r17_layer_probe.py` with `--ref-*`) | Q5, Q13 |
| 18 | Geometry / CKA / probe corrections (supplement, `geomTopPC*`) | `r33_embedding_geometry.py --arms <2026 panel>` (2025 arms linked) -> `r58/r33_c1370/` | running (tmux r58-r33) |
| 19 | Chromatin decoding (Fig 4a, sfig_chromatin_decoding, `chrom*`) and per-track tables | R55 `chromatin_decoding_results.csv`, `r55/r26/per_track_*` | exists |
| 20 | Axes of covariation (Fig 4b,d, `covMean*`), atlas arm table (R35 `arm_r2`; the CpG side of the atlas is arm-independent) | R55 `covariation_results.csv` (= R19) | exists |
| 21 | Axes example (Fig 4 loadings, `axes_examples/loadings_pred.csv`; heatmaps are arm-independent) | `fig4_exports.py` with `R58_NTV3_2026=1` (OOF loading predictions of the 2026 arms) -> `r58/fig4_exports_c1370/` | running (tmux r58-fig4) |
| 22 | SD beyond the mean (R41, tab_sd_increment, `sdInc*`), within type (R40), loadings beyond mean (R44, `covInc*`), within-type axes (R49, tab_within_axes) | R55 files | exists |
| 23 | Purity-adjusted axes (R51, tab_purity_axes, `purityInc*`) | `r51_purity_axes.py --arms <10-arm 2026 panel>` (new `--arms`, `--table-only`; other arms linked) -> `r58/r51_c1370/{type,purity}`, table, paired, b_minus_a, summary | done |
| 24 | Feature groups of predicted tracks (Fig 4d, tab_feature_groups, `fg*`) | R55 `feature_groups_b_ntv3_v2_post_functional_native.csv` | exists |
| 25 | Embedding split, validation (Fig 5b, `split*`) | trainings Q8 (full), Q9, Q10 | Q8-Q10 |
| 26 | Held-out chr20-22, validation views and global prior (Fig 5d, `unseenVal*`) and TEST global prior (`unseenPcc*`) | `outputs/ntv3_v2/unseen_chr20_22/`, `r55/unseen_loci_test_summary_test.csv` | exists |
| 27 | Held-out: probe-prior and oracle rows (Fig 5e, `priorProbe*`), validation | `r58_unseen_probe_prior.py` -> `outputs/ntv3_v2/unseen_chr20_22/summary_probe_prior.csv` | exists |
| 28 | Held-out: probe/oracle rows on TEST | `r58_unseen_test_probe.py` | Q18 gated |
| 29 | CPTAC EPIC-only CpGs (R45/R56, Fig 5e,f, `oa*`) | extraction Q1-Q2, readers Q3-Q4 | Q1-Q4 |
| 30 | GSE90496 regimes A, B, C (tab_gse90496, `gse*`) | Q6, Q11, Q12, Q14; TEST Q15-Q17 | Q6, Q11-Q17 |
| 31 | EWAS main panel (tab_ewas_auroc, `ewas*`, `ewasWin/Loss*`, `consEwas*`) | `ewas_v3/posthoc_foundation.py` -> `outputs/ewas_v3_posthoc_foundation/ntv3_v2_*` | running (tmux r58-ewas-*; ntv3_v2_pre main done) |
| 32 | EWAS sensitivity planes (tab_ewas_sens, `sens*/ctx*`) | `hal/ewas_sensitivity.py` | running (same tmux; ~1 day) |
| 33 | EWAS cross-study tables (tab_ewas_meta, `meta*`, `rank*`, Friedman / Nemenyi, `ewas_meta_sensitivity`) | `scripts/hal/r58_ewas_meta.py` (the original `analysis_cross_arm.py` is in no repository: DL + Hartung-Knapp, Holm families and Nemenyi were recovered; `--check` reproduces all four stored 2025 tables, `--build 2025` reproduces them from hal outputs) -> `outputs/r58_ewas_meta_v1/*_{2026,both}.csv` | Q20 (after the EWAS runs) |
| 34 | Bioval endpoints: FANTOM5 membership, Micro-C H1, replication timing (tab_probes RT column, `bioRt*`, `biology_endpoints`) | `bioval_v2/run_evaluation.py --arm ntv3_v2_* --out-root outputs/bioval_v2_posthoc_foundation` (the 3 endpoints of the 2025 NTv3 arms) | running (tmux r58-bioval) |
| 35 | Bioval all-pair contrasts (`consBio*`, derived/bioval_all_pair_contrasts) | `scripts/hal/r58_bioval_pairs.py` (check: the 2025 panel reproduces the 84 stored rows incl. Holm over the 3 endpoints) -> `outputs/r58_bioval_pairs/pairs_{2026,both}.csv` | script done; runs after bioval (lane r58-bioval) |
| 36 | Genomic-context decodability (CpG context, gene region, TSS; `ctx*` of tab_probes) | `run_genomic_context_decodability.py` with `GCD_OUT` (new folder, 2025 oof linked) -> `outputs/r58_genomic_context_v1/` | running (tmux r58-gcd) |
| 37 | Mean-beta decodability, full width (tab_probes, `bioMb*`, paired contrasts) | `run_mean_beta_decodability.py` with `MBD_OUT` -> `outputs/r58_mean_beta_v1/` (2025 R2 reproduced) | done |
| 38 | Same-sequence example (Fig 1a, AluY pairs, OOF mean-beta columns) | `r27_alu_example.py` (v2 arms added when their R25 files exist) -> `r58/r27_example_c1370/` | done |
| 39 | Per-CpG link (R32) | `r32_per_cpg_link.py --v2` (other arms reproduce the 2025 rho exactly) -> `r58/r32_c1370/` | done |
| 40 | Fig 1a locus export, UMAPs, k-NN blend, CpGPT/DeepCpG/Sei-only analyses | no NTv3 arm in the 2025 version | n/a |
| 41 | Loyfer endpoints | not run for the 2025 NTv3 arms either (their runs used the three endpoints above) | n/a |
| 42 | Split-network TEST read | the 2025 split (Fig 5b) is validation only | n/a |
| 43 | tab_representations (NTv3-pre/post rows), window sizes | text of the manuscript: add the 2026 rows (1,024-d, 1 Mb / 1 bp) | manuscript |

Comparability notes: (a) the 2026 readers have one seed, the 2025 numbers are 3-seed means; (b) in the paired recon-gain analyses all arms are at seed 17 (the 2025 analyses use the three seeds); (c) per-arm validation predictions exist twice for several 2025 arms (Oct runs and later re-evaluations on another panel of masked entries): `find()` of the 2025 scripts now picks the later one for some arms, so re-running those scripts unchanged would not reproduce the 2025 files; the 2026 runs use the Oct panel (`scripts/r58_panel.py`, the panel of the frozen runs and of the 2026 readers); (d) `controls_bootstrap.py --v2` checks the pairing of every arm with the first native arm and stops otherwise.

## New commands (hal, repo root; every step also prints with `R58_DRY=1 bash scripts/hal/r58_run.sh <step>`)
```
bash scripts/hal/r58_run.sh dirs            # read-only links into the 2025 / R55 folders (run once; idempotent)
bash scripts/hal/r58_run.sh r31 | fig2 | pairs | r50 | r51 | r33 | r32 | fig4 | recon_gain | anatomy | test_contrasts | types
bash scripts/hal/r58_run.sh bioval | bioval_pairs | gcd | mbd
bash scripts/hal/r58_run.sh ewas_meta        # after the v2 EWAS runs (Q20)
bash scripts/hal/r58_run.sh controls_boot    # after pull_runs (Q19)
bash scripts/hal/r58_run.sh push_controls_test_code ; [dune] env R58_TEST_OK="<who/when>" bash run_r58.sh controls_test ; bash scripts/hal/r58_run.sh pull_controls_test && bash scripts/hal/r58_run.sh controls_test_collect   # GATED (Q21-Q23)
```
Do not edit `r58_run.sh` in place while a step runs (bash reads the file lazily): write a new file and `mv` it over.

## Three 2026 outputs added 2026-12-13 (CPU, nice, 4 threads; each reproduces its 2025 file exactly before the 2026 run)
selfcheck r18 ok
type priors for 33 types in 0s (training patients per type {np.str_('TCGA-ACC'): np.int64(65), np.str_('TCGA-BLCA'): np.int64(322), np.str_('TCGA-BRCA'): np.int64(623), np.str_('TCGA-CESC'): np.int64(251), np.str_('TCGA-CHOL'): np.int64(29), np.str_('TCGA-COAD'): np.int64(232), np.str_('TCGA-DLBC'): np.int64(42), np.str_('TCGA-ESCA'): np.int64(155), np.str_('TCGA-GBM'): np.int64(40), np.str_('TCGA-HNSC'): np.int64(421), np.str_('TCGA-KICH'): np.int64(50), np.str_('TCGA-KIRC'): np.int64(251), np.str_('TCGA-KIRP'): np.int64(223), np.str_('TCGA-LAML'): np.int64(119), np.str_('TCGA-LGG'): np.int64(407), np.str_('TCGA-LIHC'): np.int64(302), np.str_('TCGA-LUAD'): np.int64(367), np.str_('TCGA-LUSC'): np.int64(281), np.str_('TCGA-MESO'): np.int64(70), np.str_('TCGA-OV'): np.int64(7), np.str_('TCGA-PAAD'): np.int64(143), np.str_('TCGA-PCPG'): np.int64(139), np.str_('TCGA-PRAD'): np.int64(397), np.str_('TCGA-READ'): np.int64(82), np.str_('TCGA-SARC'): np.int64(203), np.str_('TCGA-SKCM'): np.int64(374), np.str_('TCGA-STAD'): np.int64(294), np.str_('TCGA-TGCT'): np.int64(114), np.str_('TCGA-THCA'): np.int64(415), np.str_('TCGA-THYM'): np.int64(91), np.str_('TCGA-UCEC'): np.int64(340), np.str_('TCGA-UCS'): np.int64(52), np.str_('TCGA-UVM'): np.int64(59)})
entries kept 889852/940032; test samples kept 869/918
# R18 within-type gain

Entries: labelled test samples with a type of >= 10 training patients (32 types); skill against the global prior (skill_g) and against the per-CpG x tumour-type training mean (skill_q); between_share_of_skill = part of the arm's gain over the global prior from moving along the type shift of the prior.

```
                    arm   mse  skill_g  skill_q  slope  between_share_of_skill
 enformer_latent_native 0.012    0.469    0.143  0.730                   0.753
      sei_latent_native 0.012    0.460    0.128  0.703                   0.756
      alphagenome_locus 0.013    0.442    0.099  0.662                   0.764
ntv3_post_latent_native 0.013    0.412    0.051  0.626                   0.795
      cpgpt_large_locus 0.016    0.314   -0.107  0.429                   0.818
 ntv3_pre_latent_native 0.018    0.200   -0.292  0.245                   0.819
     regulatory_raw2492 0.013    0.450    0.111  0.691                   0.767
            ntv3_v2_pre 0.018    0.206   -0.283  0.261                   0.841
           ntv3_v2_post 0.013    0.412    0.051  0.649                   0.811
```

S2F - reference gain, all entries (negative rel_delta_mse = S2F better; gain_mse = per-entry MSE gain = between + within):

```
                      A                       B  rel_delta_mse  gain_mse  between_mse  within_mse  share_between  dskill_global  dskill_type
 enformer_latent_native       cpgpt_large_locus         -0.226     0.004        0.002       0.001          0.622          0.155        0.250
      sei_latent_native       cpgpt_large_locus         -0.212     0.003        0.002       0.001          0.623          0.146        0.235
      alphagenome_locus       cpgpt_large_locus         -0.187     0.003        0.002       0.001          0.630          0.128        0.207
ntv3_post_latent_native       cpgpt_large_locus         -0.143     0.002        0.002       0.001          0.723          0.098        0.158
     regulatory_raw2492       cpgpt_large_locus         -0.197     0.003        0.002       0.001          0.650          0.135        0.218
                   S2F4       cpgpt_large_locus         -0.192     0.003        0.002       0.001          0.643          0.132        0.213
ntv3_post_latent_native  ntv3_pre_latent_native         -0.265     0.005        0.004       0.001          0.773          0.212        0.342
           ntv3_v2_post       cpgpt_large_locus         -0.143     0.002        0.002       0.000          0.788          0.098        0.158
            ntv3_v2_pre       cpgpt_large_locus          0.158    -0.002       -0.002      -0.001          0.775         -0.109       -0.175
           ntv3_v2_post             ntv3_v2_pre         -0.260     0.005        0.004       0.001          0.781          0.206        0.334
           ntv3_v2_post ntv3_post_latent_native         -0.000     0.000        0.000      -0.000        106.047          0.000        0.000
            ntv3_v2_pre  ntv3_pre_latent_native         -0.007     0.000        0.000      -0.000          1.608          0.006        0.009
                 S2F4v2       cpgpt_large_locus         -0.192     0.003        0.002       0.001          0.655          0.132        0.213
```

S2F4 vs CpGPT by island-context x variability cell:

```
              group  rel_delta_mse  rel_delta_mse_lo  rel_delta_mse_hi  share_between  dskill_global  dskill_type
   island / var low         -0.135            -0.158            -0.117          0.325          0.126        0.157
   island / var mid         -0.155            -0.166            -0.145          0.632          0.110        0.165
  island / var high         -0.187            -0.196            -0.178          0.561          0.115        0.193
    shore / var low         -0.117            -0.132            -0.100          0.256          0.103        0.132
    shore / var mid         -0.142            -0.151            -0.133          0.637          0.105        0.155
   shore / var high         -0.193            -0.201            -0.184          0.642          0.128        0.211
    shelf / var low         -0.107            -0.134            -0.080          0.330          0.078        0.108
    shelf / var mid         -0.155            -0.167            -0.142          0.692          0.114        0.168
   shelf / var high         -0.227            -0.239            -0.214          0.660          0.151        0.255
 open sea / var low         -0.115            -0.133            -0.097          0.417          0.092        0.125
 open sea / var mid         -0.162            -0.172            -0.152          0.691          0.121        0.179
open sea / var high         -0.232            -0.240            -0.225          0.684          0.157        0.271
```

CIs for every column are in arm_skill.csv / gain_split.csv.

total 3 s
# r49_c1370: type vs global residual axes (same TCGA patients)

Cohort: 6953 training / 869 test TCGA patients, 32 types (>= 10 training patients), 405786 CpGs in the probe. Share of the global-centred training variance removed by type: 0.375.
Missing: train 0.0191, test 0.0186 of cells (-> 0 after centring); site x type means NaN (< 3 observed): 6959 of 13068768 (1636 on probe CpGs), 5922 observed cells excluded. Max |training residual mean| over 13061809 site x type combos: 1.15e-07.

## Axes

type (share of its residual variance):
```
 pc  train_share  test_share  stability  slope_test_on_train
  1        0.128       0.122      0.987                1.002
  2        0.058       0.062      0.986                0.994
  3        0.031       0.031      0.980                1.005
  4        0.027       0.026      0.973                1.003
  5        0.014       0.013      0.926                1.032
  6        0.012       0.011      0.945                1.001
  7        0.010       0.011      0.948                0.999
  8        0.009       0.009      0.925                0.988
  9        0.009       0.009      0.900                0.989
 10        0.008       0.007      0.888                0.994
```
global (share of its residual variance):
```
 pc  train_share  test_share  stability  slope_test_on_train
  1        0.155       0.142      0.995                0.996
  2        0.076       0.083      0.992                0.995
  3        0.054       0.058      0.991                1.003
  4        0.045       0.046      0.991                1.002
  5        0.031       0.030      0.985                1.010
  6        0.028       0.028      0.980                1.000
  7        0.023       0.024      0.979                0.985
  8        0.019       0.018      0.975                1.001
  9        0.017       0.018      0.964                0.999
 10        0.016       0.015      0.959                1.000
```
Top-10 share: type 0.307 (test 0.300); global 0.465 (test 0.464).
|r| between loadings, rows type PCs 1-10, columns global PCs 1-10:
```
      1     2     3     4     5     6     7     8     9     10
1   0.83  0.01  0.27  0.03  0.03  0.06  0.15  0.12  0.05  0.02
2   0.52  0.84  0.34  0.08  0.06  0.13  0.13  0.11  0.15  0.04
3   0.08  0.13  0.16  0.75  0.40  0.15  0.18  0.20  0.13  0.09
4   0.16  0.29  0.61  0.33  0.34  0.21  0.22  0.09  0.21  0.03
5   0.25  0.01  0.36  0.14  0.34  0.00  0.25  0.11  0.03  0.19
6   0.19  0.12  0.11  0.33  0.15  0.63  0.30  0.03  0.06  0.06
7   0.11  0.23  0.17  0.09  0.20  0.02  0.32  0.25  0.46  0.27
8   0.07  0.01  0.06  0.04  0.38  0.08  0.14  0.10  0.43  0.13
9   0.17  0.08  0.13  0.01  0.18  0.08  0.25  0.21  0.16  0.20
10  0.01  0.06  0.12  0.01  0.03  0.08  0.05  0.36  0.01  0.27
```
Principal-angle cosines, type vs global 10-d loading subspaces: [0.9929999709129333, 0.9829999804496765, 0.9459999799728394, 0.9160000085830688, 0.8610000014305115, 0.8009999990463257, 0.7419999837875366, 0.5149999856948853, 0.4869999885559082, 0.017999999225139618]
global vs R19 (full cohort): best |r| per PC [0.998, 0.982, 0.934, 0.927, 0.956, 0.99, 0.966, 0.855, 0.909, 0.978]; principal-angle cosines [1.0, 1.0, 1.0, 1.0, 1.0, 0.9990000128746033, 0.9980000257492065, 0.9940000176429749, 0.9729999899864197, 0.8999999761581421]

## Probe, mean over the 10 axes (increment = baseline+embedding minus baseline, 95% chromosome-bootstrap CI)
```
                            inc_hi        inc_lo        increment        r2_baseline_plus_emb        r2_embedding       
centring                    global   type global   type    global   type               global   type       global   type
tset arm                                                                                                                
raw  alphagenome_locus       0.337  0.372  0.324  0.358     0.331  0.366                0.451  0.568        0.430  0.533
     caduceus_ph_locus       0.048  0.091  0.040  0.078     0.044  0.085                0.163  0.287        0.094  0.172
     composition             0.048  0.085  0.042  0.073     0.045  0.080                0.165  0.282        0.091  0.155
     cpgpt_large_locus       0.038  0.061  0.033  0.052     0.035  0.057                0.155  0.259        0.079  0.127
     deepcpg_dna_locus       0.019  0.048  0.017  0.040     0.018  0.045                0.137  0.247        0.054  0.103
     enformer_latent_native  0.312  0.361  0.294  0.343     0.304  0.353                0.424  0.555        0.403  0.521
     ntv3_v2_post            0.349  0.381  0.327  0.365     0.338  0.374                0.458  0.576        0.439  0.545
     ntv3_v2_pre             0.048  0.087  0.040  0.073     0.044  0.081                0.164  0.283        0.097  0.170
     regulatory_raw2492      0.272  0.296  0.262  0.286     0.267  0.292                0.387  0.494        0.361  0.447
     sei_latent_native       0.190  0.224  0.180  0.209     0.186  0.217                0.305  0.419        0.262  0.343
std  alphagenome_locus       0.304  0.323  0.294  0.312     0.299  0.319                0.479  0.597        0.469  0.584
     caduceus_ph_locus       0.045  0.077  0.038  0.066     0.042  0.072                0.221  0.350        0.135  0.224
     composition             0.046  0.073  0.041  0.062     0.044  0.068                0.223  0.346        0.129  0.201
     cpgpt_large_locus       0.034  0.051  0.029  0.043     0.032  0.048                0.211  0.326        0.113  0.173
     deepcpg_dna_locus       0.017  0.041  0.015  0.033     0.016  0.037                0.195  0.315        0.088  0.149
     enformer_latent_native  0.283  0.313  0.266  0.297     0.275  0.306                0.455  0.584        0.444  0.570
     ntv3_v2_post            0.317  0.332  0.298  0.318     0.308  0.326                0.487  0.604        0.480  0.595
     ntv3_v2_pre             0.046  0.075  0.038  0.062     0.042  0.069                0.222  0.347        0.139  0.224
     regulatory_raw2492      0.241  0.254  0.232  0.247     0.237  0.251                0.416  0.529        0.397  0.499
     sei_latent_native       0.175  0.198  0.166  0.186     0.171  0.192                0.351  0.471        0.310  0.405
```
## Is the advantage spread over axes? (type)
```
tset                    arm  increment  axes_ci_above0  top_axis  top_axis_share  top2_share  min_leave_one_axis_out
 raw            composition      0.080              10         9           0.234       0.392                   0.068
 raw     regulatory_raw2492      0.292              10         4           0.156       0.288                   0.273
 raw      cpgpt_large_locus      0.057              10         9           0.207       0.348                   0.050
 raw      deepcpg_dna_locus      0.045              10         9           0.335       0.559                   0.033
 raw      caduceus_ph_locus      0.085              10         9           0.254       0.406                   0.071
 raw enformer_latent_native      0.353              10         4           0.144       0.273                   0.336
 raw      sei_latent_native      0.217              10         9           0.135       0.265                   0.208
 raw      alphagenome_locus      0.366              10         4           0.139       0.269                   0.350
 raw            ntv3_v2_pre      0.081              10         9           0.265       0.410                   0.066
 raw           ntv3_v2_post      0.374              10         4           0.139       0.268                   0.357
 std            composition      0.068              10         9           0.225       0.383                   0.058
 std     regulatory_raw2492      0.251              10         4           0.154       0.289                   0.236
 std      cpgpt_large_locus      0.048              10         9           0.207       0.351                   0.042
 std      deepcpg_dna_locus      0.037              10         9           0.344       0.576                   0.027
 std      caduceus_ph_locus      0.072              10         9           0.249       0.406                   0.060
 std enformer_latent_native      0.306              10         4           0.141       0.275                   0.292
 std      sei_latent_native      0.192              10         3           0.133       0.265                   0.185
 std      alphagenome_locus      0.319              10         3           0.137       0.273                   0.306
 std            ntv3_v2_pre      0.069              10         9           0.258       0.403                   0.057
 std           ntv3_v2_post      0.326              10         4           0.136       0.270                   0.313
```
Per-axis increments, type, raw:
```
                   arm  inc_pc1  inc_pc2  inc_pc3  inc_pc4  inc_pc5  inc_pc6  inc_pc7  inc_pc8  inc_pc9  inc_pc10
           composition    0.048    0.080    0.058    0.118    0.049    0.038    0.054    0.039    0.186     0.126
    regulatory_raw2492    0.131    0.241    0.383    0.456    0.176    0.248    0.324    0.339    0.344     0.277
     cpgpt_large_locus    0.041    0.077    0.071    0.072    0.033    0.018    0.030    0.027    0.117     0.080
     deepcpg_dna_locus    0.032    0.063    0.017    0.034    0.019    0.010    0.008    0.014    0.149     0.100
     caduceus_ph_locus    0.063    0.089    0.060    0.129    0.063    0.023    0.036    0.046    0.217     0.128
enformer_latent_native    0.158    0.267    0.457    0.507    0.240    0.325    0.372    0.422    0.427     0.356
     sei_latent_native    0.094    0.185    0.280    0.279    0.126    0.214    0.240    0.197    0.294     0.261
     alphagenome_locus    0.162    0.274    0.476    0.508    0.239    0.346    0.387    0.419    0.450     0.396
           ntv3_v2_pre    0.059    0.099    0.050    0.111    0.050    0.027    0.039    0.043    0.214     0.117
          ntv3_v2_post    0.160    0.279    0.481    0.519    0.248    0.362    0.399    0.433    0.453     0.401
```
## type minus global (paired, same chromosome bootstrap)
```
tset                          arm     quantity  b_minus_a     lo     hi
 raw                  composition    increment      0.034  0.030  0.038
 raw                  composition r2_embedding      0.064  0.059  0.067
 raw           regulatory_raw2492    increment      0.025  0.023  0.027
 raw           regulatory_raw2492 r2_embedding      0.086  0.084  0.087
 raw            cpgpt_large_locus    increment      0.021  0.018  0.024
 raw            cpgpt_large_locus r2_embedding      0.048  0.045  0.051
 raw            deepcpg_dna_locus    increment      0.027  0.024  0.029
 raw            deepcpg_dna_locus r2_embedding      0.049  0.046  0.052
 raw            caduceus_ph_locus    increment      0.042  0.037  0.045
 raw            caduceus_ph_locus r2_embedding      0.078  0.072  0.082
 raw       enformer_latent_native    increment      0.049  0.045  0.053
 raw       enformer_latent_native r2_embedding      0.118  0.114  0.122
 raw            sei_latent_native    increment      0.031  0.028  0.034
 raw            sei_latent_native r2_embedding      0.081  0.078  0.084
 raw            alphagenome_locus    increment      0.034  0.031  0.037
 raw            alphagenome_locus r2_embedding      0.103  0.100  0.106
 raw                  ntv3_v2_pre    increment      0.037  0.032  0.040
 raw                  ntv3_v2_pre r2_embedding      0.073  0.067  0.076
 raw                 ntv3_v2_post    increment      0.035  0.031  0.040
 raw                 ntv3_v2_post r2_embedding      0.106  0.102  0.109
 raw              S2F (mean of 4)    increment      0.038  0.034  0.041
 raw              S2F (mean of 4) r2_embedding      0.102  0.099  0.105
 raw                     baseline  r2_baseline      0.082  0.081  0.084
 std                  composition    increment      0.024  0.021  0.027
 std                  composition r2_embedding      0.072  0.067  0.075
 std           regulatory_raw2492    increment      0.014  0.011  0.017
 std           regulatory_raw2492 r2_embedding      0.102  0.100  0.104
 std            cpgpt_large_locus    increment      0.016  0.013  0.018
 std            cpgpt_large_locus r2_embedding      0.060  0.056  0.062
 std            deepcpg_dna_locus    increment      0.021  0.019  0.024
 std            deepcpg_dna_locus r2_embedding      0.061  0.057  0.064
 std            caduceus_ph_locus    increment      0.030  0.027  0.034
 std            caduceus_ph_locus r2_embedding      0.089  0.083  0.093
 std       enformer_latent_native    increment      0.030  0.026  0.035
 std       enformer_latent_native r2_embedding      0.127  0.122  0.130
 std            sei_latent_native    increment      0.021  0.018  0.024
 std            sei_latent_native r2_embedding      0.095  0.091  0.098
 std            alphagenome_locus    increment      0.019  0.016  0.022
 std            alphagenome_locus r2_embedding      0.116  0.112  0.118
 std                  ntv3_v2_pre    increment      0.027  0.023  0.030
 std                  ntv3_v2_pre r2_embedding      0.085  0.079  0.088
 std                 ntv3_v2_post    increment      0.018  0.014  0.023
 std                 ntv3_v2_post r2_embedding      0.115  0.111  0.118
 std              S2F (mean of 4)    increment      0.022  0.019  0.026
 std              S2F (mean of 4) r2_embedding      0.113  0.110  0.116
 std                     baseline  r2_baseline      0.099  0.097  0.101
 raw         gap S2F - genomic FM    increment     -0.002 -0.004  0.001
 raw  gap S2F - methylation model    increment      0.014  0.012  0.016
 raw gap S2F - measured chromatin    increment      0.013  0.011  0.015
 raw        gap S2F - composition    increment      0.003  0.001  0.005
 std         gap S2F - genomic FM    increment     -0.006 -0.009 -0.004
 std  gap S2F - methylation model    increment      0.004  0.001  0.006
 std gap S2F - measured chromatin    increment      0.008  0.006  0.010
 std        gap S2F - composition    increment     -0.002 -0.004  0.000
```
## S2F (mean of 4) minus each group, increment
```
centring tset               A                  B  inc_A_minus_B    lo    hi
  global  raw S2F (mean of 4)         genomic FM          0.246 0.240 0.252
  global  raw S2F (mean of 4)  methylation model          0.263 0.256 0.269
  global  raw S2F (mean of 4) measured chromatin          0.023 0.019 0.026
  global  raw S2F (mean of 4)        composition          0.244 0.239 0.250
  global  std S2F (mean of 4)         genomic FM          0.221 0.216 0.226
  global  std S2F (mean of 4)  methylation model          0.240 0.234 0.245
  global  std S2F (mean of 4) measured chromatin          0.026 0.024 0.029
  global  std S2F (mean of 4)        composition          0.220 0.215 0.224
    type  raw S2F (mean of 4)         genomic FM          0.244 0.240 0.249
    type  raw S2F (mean of 4)  methylation model          0.277 0.272 0.281
    type  raw S2F (mean of 4) measured chromatin          0.036 0.032 0.039
    type  raw S2F (mean of 4)        composition          0.248 0.243 0.252
    type  std S2F (mean of 4)         genomic FM          0.215 0.211 0.219
    type  std S2F (mean of 4)  methylation model          0.243 0.239 0.248
    type  std S2F (mean of 4) measured chromatin          0.035 0.032 0.037
    type  std S2F (mean of 4)        composition          0.218 0.214 0.222
```
All pairwise arm differences in paired.csv.

940032 masked entries in 918 test samples
stratum pmd: done
stratum rt: done
stratum tss: done
stratum density: done
stratum gc: done
stratum probe: done
stratum ctx_x_var: done
stratum pmd_x_var: done
wrote ['README.txt', 'contrasts_genomic.csv', 'levels.csv', 'strata_genomic.csv']
R51 2026 check: the panel (PANEL51) holds no 2025 NTv3 arm, so "S2F (mean of 4)" of r58/r51_c1370 = enformer, sei, alphagenome, ntv3_v2_post.

## Multi-seed (decision Vincenzo 2026-12-14: "do everything multi-seed for consistency")
Rule: every NTv3-2026 analysis uses the SAME seeds as the 2025 NTv3 arms of that analysis (three seeds = 17/42/97 where 2025 had three, nothing to add where 2025 had one). The seeds set only the initialisation of the
evaluation network (same split, panels and masks, mask seed 17001). Code switch: `R58_MS=1` (helper `scripts/hal/r58_ms.py`; `R58_SEEDS=17` restricts to seed 17 for equivalence checks); every multi-seed output goes to a `*_ms` folder, the seed-17 files
and the R55 freeze (`configs/experiments/test_ntv3_v2_v1`, final) are never rewritten. Steps: `scripts/hal/r58_ms_run.sh <step>` (hal, `R58_DRY=1` prints), `run_r58_ms.sh <train|test>` (dune GPU 2, new file, `run_r58.sh` untouched).

### Inventory (2025 seeds from the run dirs / test tables on hal and the paper text: Supplementary Note on implementation, "three seeds ... CPTAC and GSE90496 without retraining used these networks")
| Analysis (2026 arm) | 2025 NTv3 seeds | 2026 seeds now | To add |
|---|---|---|---|
| Main masking network: validation, one test read, mask sweep, Table 1 | pre 17/42/97, post 17/42/97 | 17 | **42, 97 for both arms: 4 trainings + 4 test reads** |
| Paired test contrasts (11 confirmatory, post vs pre, 2026 vs 2025), per-sample table, per-type skill and S2F-minus-reference deltas, error anatomy, genomic strata, R18 type prior and gain split, Table 1 seed SD | derived from the 3-seed test predictions (seed mean; contrasts per seed + mean) | seed 17 | CPU only: recompute from seeds 17/42/97 (`ms_tables`) |
| Reconstruction gain: locus oracle, gain by variability decile, genomic strata of the gain (validation predictions, `relGain*`, `relStrata*`) | 3 seeds | seed 17 for every arm | CPU only (same step) |
| Held-out chr20-22: validation rows, probe-prior / oracle rows, test rows (Fig 5b-e) | **NTv3-pre 17/42/97; NTv3-post 17 only** (paper: "three seeds ... for AlphaGenome, NTv3-pre and the CpGPT DNA encoder") | 17, both arms | **NTv3-pre 2026: 42, 97 (2 trainings, held-out loci)**; NTv3-post-2026 nothing (2025 had one seed) |
| CPTAC EPIC-only CpGs (frozen TCGA readers per seed, Fig 5e,f) | 17/42/97 both arms | 17 | CPU only: frozen readers of seeds 42/97 on the EPIC stores (`cptac_ms`) |
| GSE90496 regimes A, B (frozen TCGA readers) | 17/42/97 both arms | 17 | CPU only, gated test read of the 280 GSE samples per new seed (`gse_ms`) |
| GSE90496 regime C (retrained in GSE90496) | 17 only | 17 | nothing |
| PCA-128 controls (validation and test) | NTv3 17 only (b2 ntv3 runs: seed_17) | 17 | nothing |
| Chromatin split enc/orth (Fig 4c / 5b) | NTv3-post 17 only | 17 | nothing |
| Seed-free (no evaluation network): probes of level / SD / beyond composition, matched pairs, covariation, chromatin decoding, layer sweep, EWAS (main, sensitivity, meta), bioval, genomic context, mean-beta, geometry, trees, R49-R51, feature groups | no seeds | - | nothing |
Not needed: GSE40279 external reconstruction (3 seeds in 2025 outputs, not in the paper), validation-only controls bootstrap (seed 17 for every arm in 2025 too).
Held-out asymmetry to confirm with Vincenzo: the literal rule gives NTv3-pre-2026 three seeds and NTv3-post-2026 one seed there (as 2025). Adding post 42/97 would cost 2 more trainings (~2.8 GPU-h) and is not in the queue.

### What was prepared (all on branch mission/state-info-analyses, hal repo; dune files new)
* Configs: `scripts/hal/r58_ms_make_configs.py` writes `configs/experiments/r58_ms/{masking,unseen_chr20_22}/<arm>__seed{42,97}.yaml` (copy of the seed-17 config; only `experiment.name` and `training.seed` differ, plus
  `save_epoch_checkpoints: false` for masking to spare the dune disk). The output root is the same as seed 17 (`outputs/ntv3_v2/{masking,unseen_chr20_22}/benchmark`): the new run dirs are `.../seed_42`, `.../seed_97` next to `seed_17`
  (every script finds runs by arm and seed in that layout); seed 17 is not touched. `run_masking_benchmark.py --dry-run` OK on hal and on dune (cpu copies of the configs; no GPU touched).
* Test read of the new seeds: `scripts/hal/r58_ms_test_eval.py` + `src/cpg_repr_benchmark/experiments/r58_ms_gate.py` (clones of `r58_controls_*`; policy `tcga_ntv3v2_ms_freeze_v1`, manifest `configs/experiments/test_ntv3_v2_ms_v1/freeze_manifest.json`, seeds 42/97).
  `freeze` hashes best.pt, configs, splits, prior, store and the code; the manifest is final only if `R58_TEST_OK` is set (value for these reads: `Vincenzo-2026-12-14-multiseed`, recorded in the manifest); `run --execute` refuses without it, never overwrites,
  and prints `step k/4`. Dry check done: `freeze` on the seed-17 runs stops at "evaluation/test already exists" and writes no manifest (the clone is not able to touch a finished test read).
* Analysis scripts made seed-aware with the helper (default behaviour unchanged): `state_info_cohort.load_test_predictions`, `error_anatomy_genomic.py --v2`, `r58_error_anatomy.py`, `r55_ntv3v2_test_tables.py`, `r58_test_contrasts.py` (per-seed rows + `mean` row with the same draw,
  `tend_to_flag`, Holm per seed), `r58_type_deltas.py`, `run_locus_oracle.py` / `plot_advantage_by_variability.py` / `run_genomic_stratified.py` (via `r58_panel.SEEDS_MS`), `r58_cptac_v2.py`, `r58_gse90496_v2.py` (`--seeds`, `analyze` multi-seed), `r58_unseen_probe_prior.py`,
  `r58_unseen_test_probe.py`, `unseen_loci_summary.py` (`UNSEEN_WRITE` = new folder), `make_table1_seed_sd.py` (rows of the 2026 arms).
* Equivalence checks (R58_MS=1 R58_SEEDS=17 must give the stored seed-17 files): see "Checks" below.

### Commands (queue Q24-Q38 of the mission file; hal repo root, dune cwd /raid/DATASETS/cpg-representation-paper)
```
bash scripts/hal/r58_ms_run.sh push_ms                                                   # configs + gated test code -> dune eval/
bash run_r58_ms.sh train r58_ms/masking/ntv3_v2_pre__seed42.yaml                         # dune GPU 2, one at a time (also post__seed42, pre__seed97, post__seed97)
bash run_r58_ms.sh train r58_ms/unseen_chr20_22/ntv3_v2_pre__seed42.yaml --prior-workers 1   # (and seed97), as R55
bash scripts/hal/r58_ms_run.sh pull_ms && bash scripts/hal/r58_ms_run.sh val_ms          # run dirs -> hal, validation table, stops if a seed is >5% from seed 17 or not 120 epochs
bash scripts/hal/r58_ms_run.sh unseen_val                                                # chr20-22 validation + probe/oracle rows of NTv3-pre-2026 seeds 42/97, stacked tables in outputs/ntv3_v2/unseen_chr20_22_ms
bash scripts/hal/r58_ms_run.sh cptac_ms                                                  # links, accept (3 seeds), infer 42/97, analyze -> outputs/paper_r58_cptac_v1_ms
env R58_TEST_OK=Vincenzo-2026-12-14-multiseed bash run_r58_ms.sh test                    # dune: freeze (final) + one-shot TEST read of the 4 main runs
bash scripts/hal/r58_ms_run.sh pull_ms_test
env R58_TEST_OK=Vincenzo-2026-12-14-multiseed bash scripts/hal/r58_ms_run.sh unseen_test # chr20-22 TEST rows (global/probe/oracle) of NTv3-pre-2026 seeds 42/97 -> test_eval_probe_oracle_ms
env R58_TEST_OK=Vincenzo-2026-12-14-multiseed bash scripts/hal/r58_ms_run.sh gse_ms      # GSE90496 A/B test read for seeds 42/97, then the multi-seed summary -> outputs/r58_gse90496_v1/analysis_ms
bash scripts/hal/r58_ms_run.sh ms_tables                                                 # seed means, contrasts, strata, R18, per-type, recon gain -> *_ms folders
```
Outputs: `outputs/paper_ntv3v2_test_v1_ms` (metrics_all_masks, summary_mask050, mask_sweep, table1_seed_sd, per_sample, error_by_type, paired_delta_mse_test_ntv3v2_all, error_by_type_s2f2026_*), `outputs/paper_error_anatomy_r58_v1_ms`, `outputs/paper_error_anatomy_r58_ntv3v2026_ms`,
`outputs/paper_state_info_v1/r58_ms/r18`, `outputs/r58_recon_gain_ms`, `outputs/r58_recon_gain_strata_ms`, `outputs/paper_r58_cptac_v1_ms`, `outputs/r58_gse90496_v1/analysis_ms`, `outputs/ntv3_v2/unseen_chr20_22_ms`, `outputs/ntv3_v2/unseen_chr20_22/test_eval_probe_oracle_ms`.
Order and gates: validation of every training first (`val_ms` after the seed-42 trainings and again after all six); the TEST reads (dune `test`, `unseen_test`, `gse_ms`) only after that, under the ok of 2026-12-14; GSE `infer` refuses a seed whose output folder exists.

### Cost (L40S, dune GPU 2; unmeasured for 1,024-d networks, scaled from measured runs)
Measured: R55 main networks on the A100 of GPU 0 (shared) 5.2 h each (pre 22:52 -> 04:05, post 04:17 -> 09:29), held-out 2.1-2.2 h; PCA-128 on the L40S 1.8 h vs 2.9 h on the A100 in 2025 (ratio 0.62).
Estimate: main network 3.3 h (range 3-5.5 h), held-out 1.4 h (1.3-2.2 h), test read 0.25 h per run => 4 x 3.3 + 2 x 1.4 + 1.0 = **17.0 GPU-h** (worst case 27). One training at a time (dune RAM: 15 GB TCGA matrix per training); GPU memory of the networks not measured (R58 PCA-128 runs showed < 1 GB; `min_free_gb: 8` as Q7-Q12).
Hal CPU: cptac_ms ~1 h, unseen_val ~0.3 h, unseen_test ~0.5 h, gse_ms ~0.7 h, ms_tables ~2 h (bootstraps of 3 seeds), pulls minutes. Wall time: about 17 h GPU + 4-5 h CPU in series ~ 22 h, plus the guard's waiting time for GPU 2 (10 h on 2026-12-13/14).

### Checks (2026-12-14, hal CPU, `R58_MS=1 R58_SEEDS=17` must reproduce the stored seed-17 files; outputs deleted afterwards)
* byte-identical: `r55_ntv3v2_test_tables.py` (metrics_all_masks, summary_mask050, mask sweep, per_sample, error_by_type), `r58_test_contrasts.py` (paired_delta_mse_test_ntv3v2_all incl. the assertion against the r55 post-vs-pre row),
  `r58_type_deltas.py` (kmer, caduceus, cpgpt tables), `r58_error_anatomy.py` (strata, reliability, tails, per_sample), CPTAC (`results`, `results_per_seed`, `contrasts`, `per_tissue`, `prior_only`).
* numerically identical (max |diff| 0.0): GSE90496 `analyze` (summary, contrasts), `error_anatomy_genomic.py --v2` (all 294 + 343 stored rows; the stored folder predates later added arms, the new run has 441 + 490 rows), R18 (`arm_skill.csv`; stored `gain_split.csv` is a byte prefix of the new one: rows added by the later S2F4v2 commit).
* `tests/test_r58_ms.py` (2 tests: seeds, manifests, output suffix). `r58_ms_run.sh <step>` with `R58_DRY=1` for all steps; `run_r58_ms.sh` dry-run on dune; `run_masking_benchmark.py --dry-run` OK on hal and dune for a masking and a held-out config (cpu copies, no GPU; the dry-run dirs they leave in the seed folders were deleted).
* NOT verifiable before the runs exist: seeds 42/97 end to end (`freeze` / `run --execute` of `r58_ms_test_eval.py` beyond the refusal on seed-17 runs, `pull_ms`, `val_ms`, `unseen_val`, `unseen_test`, CPTAC `infer` of new seeds, `gse_ms infer`, the 3-seed paths of `ms_tables`); the loops are the 2025 ones (3-seed code paths), the helper is unit-tested.
