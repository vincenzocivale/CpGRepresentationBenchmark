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
