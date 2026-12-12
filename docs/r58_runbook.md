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
* Not prepared (Supplementary elements that include the 2025 NTv3 arms and have no 2026 version; scripts exist, arms fixed or need `--arms`): R51 purity axes (`r51_purity_axes.py`: no `--arms`, loops over all arms), R50 matching stringency, R31 trees stacking, R32 per-CpG link, R33 geometry, R35 axis atlas join, genomic-context decodability (`run_genomic_context_decodability.py`: arm choices fixed), mean-beta decodability, bioval_v2 (4DN / FANTOM5 / Loyfer / replication-timing: `bioval_v2/run_evaluation.py --arm` through `load_arm_specs`, ntv3_v2 arms resolve), PCA-128 / split TEST reads, k-NN blend, k-mer comparison tables. Replication timing as a probe target (R25 `rt`) and R49 within-type axes exist for 2026 (r55).
