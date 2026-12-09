# R55 runbook: NTv3 v2 (revised checkpoints, 1 Mb) through the paper's NTv3 analyses

Arms: `ntv3_v2_pre` = HF `InstaDeepAI/NTv3_pretrained` (rev fd58207), `ntv3_v2_post` = HF `InstaDeepAI/NTv3_tracks_1mb` (rev a5a644f). v1 arms (`ntv3_pre_latent_native`,
`ntv3_post_latent_native`) are never touched: every v2 output goes to a new folder (`outputs/paper_state_info_v1/r55`, `outputs/ntv3_v2`, `data/cache/representations/ntv3_v2_*`).
Single seed (17) for every new training run. Nothing in this file has been launched on a GPU; the hal GPU is not to be used (kernel panic 2026-12-07).

## 0. What the extractor does (verified on CPU, 2026-12-09)
* Representation = decoder output `embedding` (1024-d, before the LM and bigWig heads) at the cytosine of each CpG (1 bp, no pooling), forward strand, float16 store.
  Same definition for pre and post (v1: 1536-d final deconv output, 64 kb windows).
* Window 1,048,576 bp. Greedy packing over the 408,399 registry CpGs sorted by (chr, pos): the window's centre region [c0, c0+393,216) is read, c0 = first uncovered CpG, so every
  CpG gets exactly one vector and has >= 327,680 bp of context on each side. 5,926 windows (mean 68.9 CpGs, median 47, max 1,711), 49 of them padded with N at chromosome ends.
  393,216 = the crop the tracks model uses for its heads (checked: head applied to `embedding[327,680:720,896]` == the model's own track output, max |diff| 0).
* post reads the soft-masked 16-symbol alphabet (vocab 6-15), pre the uppercase 11-symbol one. **FASTA: `data/external/reference/hg38.fa` (UCSC, soft-masked)** for both v2 arms
  (the NCBI analysis set used by the v1 arms has no lowercase: it would silently feed the tracks model unmasked repeats; the script refuses a non-soft-masked FASTA for v2_post).
  The two FASTAs are identical on chr1-22, X except N/IUPAC runs and centromere models (no registry CpG inside; pre output on the same window is bit-identical).
* post: `skip_lm_head=True, skip_bed_head=True, track_indices=[0]` (no 7,362 x 393,216 tensor); the trunk is NOT species-conditioned in v2 (`enable_trunk_conditioning: false`),
  the species id (human = 19) only reaches the head: the embedding is identical for any species id (checked, max |diff| 0).
* Resume: every 50 windows are written atomically to `<out>.parts/part_*.npz`; rerun the same command to continue; the final h5 is assembled only when all 119 shards exist
  (parts dir carries a run identity: another registry/window/dtype/checkpoint refuses to mix). `--first-windows N` = smoke on the first N windows (use another `--out`).
  `--dummy` = weight-free stand-in (pipeline/wiring checks, never a result).

## 0b. Smoke-test numbers (CPU, hal, 16 threads on a loaded machine; window 4722 = chr6:31.46 Mb, 1,711 CpGs, 45.8% lowercase tokens)
| | v2_pre fp32 | v2_post fp32 | v2_pre bf16 autocast | v2_post bf16 autocast |
|---|---|---|---|---|
| forward, 1 window | 128 s | 125 s | 321 s (no bf16 hardware on this CPU) | 320 s |
| peak process RSS (model 2.8 GB incl.) | 37.0 GB | 37.0 GB | 30.7 GB | 30.7 GB |
Output (1, 1,048,576, 1024) from `embedding`; (1,711, 1,024) rows read; all finite; |value| max 915 (pre, sd 20.9) / 13.7 (post, sd 0.30), far below the float16 limit.
bf16 vs fp32, same 1,711 rows: row cosine mean 0.999996 (post) / 1.000000 (pre), min 0.99997; relative L2 error mean 0.28% (post) / 0.24% (pre), max 0.85% / 1.25%;
per-dimension correlation >= 0.9999 (post) / 0.9997 (pre). float16 storage error alone: 2e-4. 
Position mapping: embeddings of the same genomic base from two windows shifted by 1,024 bp agree (1-cos 4e-8 pre, 1e-5 post), while the neighbouring base is 1e-3 / 4e-4 away; same base is the best match in 100% (pre) / 97-99% (post) of 400 positions.
Registry audit with the real FASTA and the dummy model over all 5,926 windows: 0 CpG-motif mismatches in 408,399 loci, 50 s on one CPU core, 0.7 GB RAM.
Forward FLOPs (torch FlopCounterMode on the meta device): 112.4 TFLOP per 1 Mb window (convolutions 94.9, matmul/attention 17.5), 666 PFLOP per variant; 703.3 M (pre) / 711.3 M (post) parameters.
Memory on the GPU is read from the CPU peak RSS (tensors of 1-4 GB are mmapped, so RSS ~ live peak): fp32 ~33-37 GB, bf16 autocast ~29-31 GB (autocast keeps the norms in fp32; a pure `model.bfloat16()` would be ~18 GB but is not implemented).
With the full 7,362-track head (not used here: `track_indices=[0]`) post would need +13 GB (393,216 x 7,362 x 4 B output + layer norm).
| GPU class | fits (1 Mb) | fp32 (TF32 off, v1 protocol), h per variant | bf16 autocast, h per variant |
|---|---|---|---|
| A100 40 GB | fp32 only with ~36 GB free (tight); bf16 yes | 15-25 (v1 anchor below) | 4-8 |
| L40S 46 GB | yes | 4-7 | 2.5-4 |
| RTX PRO 5000 48 GB | yes | 5-8 | 2.5-5 |
| RTX 4090 / TITAN RTX 24 GB | no | - | - |
Projections, nothing measured on a GPU. Anchor: the v1 post extraction on hal's A100 (fp32, TF32 off) ran 8.6 h for 47,614 windows of 64 kb, about 10 TFLOP/s effective; other classes scale by fp32 peak
(A100 19.5, L40S 91.6, RTX PRO 5000 ~70 TFLOP/s) at 30-50% efficiency; bf16 assumes 2.5-4x over fp32. The extractor logs the real `gpu_mem_gb` after the first window: check it in the smoke run.

## 0c. Predicted tracks for Fig 4d (added 2026-12-09, Vincenzo: v2_post also writes the 7,362 tracks, same pass, bf16)
`--save-tracks --out-tracks <h5>` (v2_post only): the model's own `bigwig_head` (FiLM layer norm + linear + softplus, human species token) is applied to the CpG rows gathered from the
decoder embedding (the head is position-wise and every CpG lies in the cropped centre 327,680..720,896), so no 393,216 x 7,362 tensor is built (+0.05 GB GPU at most). Same shards (`fun` in each
`part_*.npz`), same resume (the run identity includes `save_tracks`: shards of a run with tracks are refused without it and vice versa), atomic writes. The embedding store is bit-identical with or without tracks.
Store: `<out-tracks>` float16 `embedding` (408,399 x 7,362 = 6.0 GB), `cpg_idx`, `chromosome`, `coordinate` (same rows/order as the latent store), `track_id` (7,362 file ids = column order, hg38 head order),
sidecars `<out-tracks>.json` and `<out-tracks>.tracks.csv` (file_id, track_mean, biosample_type, tissue, assay, strand, experiment_target, species, dataset). Values are softplus outputs (v1 `functional_native` convention).
CPU check (hal, fp32, window 0): tracks at the CpG rows vs the model's own `bigwig_tracks_logits[:, row - 327,680]`: max |diff| 7e-7 (float32 rounding; gathered vs full-matrix matmul); window 1 (693 CpGs): see journal. Unit test `test_v2_save_tracks_shards_resume_and_default_unchanged`.

## 1. GPU extraction (any machine with >= 40 GB free GPU memory; see the table in the report)
Bundle on hal: `/data2/home/vcivale/bundles/ntv3v2_r55/` (code.tar.gz, hg38.fa.gz 0.9 GB, hg38.fa.fai, array_cpg_map.parquet 8 MB, hf_models.tar 5.4 GB, SHA256SUMS, setup.sh).
Copy it (machines that cannot reach hal: through the iMac). Before launching on a shared machine: check that the GPU has no foreign (or invisible container) processes, pick it with `CUDA_VISIBLE_DEVICES=<n>`
(`--min-free-mib` polls device 0 of that selection and waits instead of crowding others). Then on the GPU machine:
```
bash setup.sh                      # checks sha256, unpacks into ~/ntv3v2_r55, venv + pins (PIP=0 to reuse an env; install the torch wheel that matches the GPU), runs the tests + a dry run
cd ~/ntv3v2_r55; export PYTHONPATH=$PWD/src HF_HOME=$PWD/hf HF_HUB_OFFLINE=1
# smoke (3 windows, a few minutes at most on a free GPU): check "first batch done; peak {gpu_mem_gb ...}" and n_motif_mismatch 0
python scripts/build_ntv3_post_embedding.py --variant v2_post --first-windows 3 --out /tmp/smoke_v2_post.h5 --dtype float32
# full runs, one after the other (the machine's own GPU lock if it has one)
python scripts/build_ntv3_post_embedding.py --variant v2_post --out data/cache/representations/ntv3_v2_post_latent_1mb.h5 --dtype float32 --min-free-mib 36000 2>&1 | tee ntv3_v2_post.log
# add  --save-tracks --out-tracks data/cache/representations/ntv3_v2_post_tracks_1mb.h5  to the v2_post command to also write the 7,362 tracks (decision 2026-12-09: yes, with --dtype bfloat16 on one dune A100)
python scripts/build_ntv3_post_embedding.py --variant v2_pre  --out data/cache/representations/ntv3_v2_pre_latent_1mb.h5  --dtype float32 --min-free-mib 36000 2>&1 | tee ntv3_v2_pre.log
```
Progress lines: `<n>/408399 loci, <k>/5926 windows` every 200 windows (the ETA is read from these). `--dtype bfloat16` = autocast (CPU test: row cosine 0.999996 vs fp32, relative L2 error 0.28%);
v1 used fp32 with TF32 off, so fp32 is the default. A crash or kill: rerun the same command.
Copy back to hal: `data/cache/representations/ntv3_v2_{pre,post}_latent_1mb.h5{,.json}` (847 MB + 1.5 kB each), `rsync -a` into the same folder in the benchmark repo.

## 2. Register the arms (hal, seconds)
```
cd /data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark; PY=~/miniconda3/envs/cpg-repr-benchmark/bin/python
$PY scripts/audit_representation_store.py --store data/cache/representations/ntv3_v2_post_latent_1mb.h5 --n 600 --hash   # same audit as the v1 stores (also for _pre)
$PY scripts/register_ntv3_v2_arms.py --check      # sidecars sane? prints what it would write
$PY scripts/register_ntv3_v2_arms.py              # configs/posthoc/ntv3_v2_arms.yaml + configs/experiments/ntv3_v2/{masking,unseen_chr20_22}/<arm>__seed17.yaml
```
Writing `configs/posthoc/ntv3_v2_arms.yaml` makes `ntv3_v2_pre` / `ntv3_v2_post` appear in `state_info_common.ARMS` (as Caduceus R34) and in `embedding_eval.load_arm_specs`; v1 entries are unchanged.
Always pass `--arms ntv3_v2_pre ntv3_v2_post` and `STATE_INFO_OUT` as below, so that no v1 result is recomputed or overwritten.

## 3. CPU analyses on hal (reads the stores; ~2 arms; hal is shared: prefix + 4 threads)
```
export R=outputs/paper_state_info_v1/r55 PY=~/miniconda3/envs/cpg-repr-benchmark/bin/python
export PRE="nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=scripts/hal STATE_INFO_OUT=$R"
mkdir -p $R/logs; ln -sfn ../r18 $R/r18; ln -sfn ../r31 $R/r31      # arm-independent caches (type priors, tree columns) shared read-only with the v1 root
A="--arms ntv3_v2_pre ntv3_v2_post"; C="COMP_FEATURES=c1370"
# a. probes: level, variability, beyond composition (+ RT, EWAS tasks), saved OOF predictions     -> $R/r25_c1370/{results,partition}.csv, oof_*.npz     ~1 h
env $C $PRE $PY -u scripts/hal/r25_beyond_composition.py $A
# b. covariation probe, 10 axes (Fig 1e covariation, Fig 3d row)                                  -> $R/r19_c1370/{results,stability}.csv               ~5 min
env $C $PRE $PY -u scripts/hal/r19_covariation_probe.py $A --no-trees
# c. composition-matched pairs (needs a.)                                                         -> $R/r27_c1370/matched_pairs.csv                      ~10 min
env $C $PRE $PY -u scripts/hal/r27_same_sequence_different_state.py $A
# d. SD vs mean (Fig 2b, "variability increment") and within-type SD                              -> $R/r41_c1370, $R/r40_c1370                          ~15 min
env $C $PRE $PY -u scripts/hal/r41_r40_sd_vs_mean.py $A
# e. covariation beyond mean/SD                                                                   -> $R/r44_c1370                                        ~15 min
env $C $PRE $PY -u scripts/hal/r44_loading_vs_mean.py $A
# f. Fig 3e: within-type vs global axes (seed the arm-independent axes/baselines from the v1 run, then the two centrings and the table)   ~20 min
for c in type global; do mkdir -p $R/r49_c1370/$c; for f in targets.npz axes.csv cohort.json baseline.npz reps_baseline.npz; do ln -sfn $PWD/outputs/paper_state_info_v1/r49_c1370/$c/$f $R/r49_c1370/$c/$f; done
  env $C $PRE $PY -u scripts/hal/r49_within_type_axes.py --centring $c $A; done
env $C $PRE $PY -u scripts/hal/r49_within_type_axes.py --summary --table-only $A       # -> $R/r49_c1370/table.csv (needs both centrings; composition/baseline rows from the v1 run, not recomputed)
# g. chromatin decoding of 4,059 ENCODE peak sets (composition independent: no COMP_FEATURES; the longest step, v1 took 4.5 h per NTv3 arm)   -> $R/r26/{results,per_track_*}.csv
$PRE $PY -u scripts/hal/r26_chromatin_decodability.py $A
# optional: Fig 2a CIs (fig2_deltas.py: ARMS list is fixed in the script; not prepared), matching stringency (r50), trees stacking (r31)
```
Fig 3d row = `$R/r19_c1370/results.csv` (arm, pc, r2): `r35_axis_atlas.py` only joins these, it does not need to be rerun.
v1 had these same analyses as one run per arm (files `arm_<arm>.csv` per script, results.csv concatenated): the v2 folders are separate, so the v1 results.csv are untouched.
Wiring check with the dummy stores (numbers meaningless): a-d, e (r44) and g in `--smoke` mode (20,000 CpGs, all pass); r19 and r49 in full (r19 23 min for the two arms because the PCA-512 fits were not cached yet: run
a. first and it is ~5 min; r49 4.7 min per centring, `--summary --table-only` 4 s, wrote `table.csv` with both arms).

## 4. Evaluation network on validation patients (GPU; ~3.5-4 h per run on a shared A100 for the v1 arms; 120 epochs, seed 17)
Needs, on the GPU machine: the repo (src, scripts/run_masking_benchmark.py + imports, configs), `data/methylation/tcga_array_official_full.h5` (15 GB, read into RAM),
`outputs/encode_atlas_v1/{patients,loci_seen}.npz`, `outputs/unseen_chr20_22/loci_protocol_chr20_22.npz` (< 1 MB), `data/cpg/registries/array_cpg_map.parquet`, the two v2 stores (1.7 GB; RAM 2 x 1.7 GB float32 per run).
```
CUDA_VISIBLE_DEVICES=<n> python scripts/run_masking_benchmark.py --config configs/experiments/ntv3_v2/masking/ntv3_v2_post__seed17.yaml --mode all          # then ..._pre
CUDA_VISIBLE_DEVICES=<n> python scripts/run_masking_benchmark.py --config configs/experiments/ntv3_v2/unseen_chr20_22/ntv3_v2_post__seed17.yaml --mode all   # then ..._pre
```
Outputs: `outputs/ntv3_v2/masking/benchmark/...` and `outputs/ntv3_v2/unseen_chr20_22/benchmark/...` (the v1 folders are not touched). Checked with `--dry-run` on CPU (config copy with `device: cpu`):
masking `train_loci=408399 patients 7342/918/918`, unseen `train_loci=388599` (dummy store). Held-out-chromosome summary (validation, mac_pcc):
`UNSEEN_OUT=outputs/ntv3_v2/unseen_chr20_22 $PY scripts/hal/unseen_loci_summary.py`  (-> `.../summary_runs.csv`; the v1 file is not rewritten).
Copy the run dirs back to hal if the training ran elsewhere (best.pt + history.json + evaluation/ are small; `save_epoch_checkpoints: false` in the unseen configs, set it in the masking ones if disk is short).

## 5. The one TEST read (NOT RUN; needs Vincenzo's explicit authorisation, run dirs of section 4 on hal)
Clone of the R36 Caduceus procedure (gate `ntv3v2_gate.py`, policy `tcga_ntv3v2_freeze_v1`, seed 17 only). The TEST split stays locked until a final manifest exists.
```
$PY scripts/hal/ntv3v2_test_eval.py freeze                           # checks best.pt (120 epochs, argmin validation MSE), hashes the 2 runs, DRAFT manifest (locked)
$PY scripts/hal/ntv3v2_test_eval.py freeze --authorize "<who/when>"  # only after Vincenzo's ok: final manifest, test authorised
$PY scripts/hal/ntv3v2_test_eval.py run                              # preflight only (hashes + authorisation)
GPU_LOCK=/tmp/gpu.lock $PY scripts/hal/ntv3v2_test_eval.py run --execute   # evaluates evaluation/test of each run once (GPU)
```
Per-sample skill (Fig 1e, Fig 4a) = `skill_vs_prior` in `<run>/evaluation/test/seen/mask_0.50/metrics.json`. Not prepared (after the read, CPU only): clone of `scripts/hal/r36_caduceus_test_tables.py`
for the tables behind Fig 2d-f (per-type skill, type prior R18).
Checked: `--help`, gate unit tests (locked without a final manifest), `run` fails closed without a manifest. The freeze/run path itself needs finished runs and was not executed.

## 6. Inventory: what consumes the v1 NTv3 arms (time for the two v2 arms; none re-runs another arm: every command writes to the v2 folder)
| Paper element | Script | CPU/GPU | Reads | v2 output | Time (v1 per arm) |
|---|---|---|---|---|---|
| Fig 1e/2a/4a probe R2 of mean beta; variability (SD probe); Fig 1e beyond composition (residual) | `scripts/hal/r25_beyond_composition.py` | CPU | store, composition c1370 | `r55/r25_c1370/{results,partition}.csv`, `oof_*.npz` | ~1 h (30 min) |
| Fig 2b variability increment over mean (sdBinInc), within-type SD | `r41_r40_sd_vs_mean.py` | CPU | store, `r18/type_prior.npz` (shared) | `r55/r41_c1370`, `r40_c1370` | ~15 min (5 min) |
| Fig 1e matched pairs AUROC | `r27_same_sequence_different_state.py` | CPU | r25 OOF | `r55/r27_c1370/matched_pairs.csv` | ~10 min |
| Fig 1e covariation (mean R2 over 10 axes), Fig 3d per-axis R2 | `r19_covariation_probe.py --no-trees` | CPU | store, TCGA training matrix | `r55/r19_c1370/results.csv` | ~5 min (2 min) |
| Fig 3e increment beyond mean/SD, global (light) vs within type (solid); text covInc | `r49_within_type_axes.py` (+ `r44_loading_vs_mean.py`) | CPU | store, v1 axes/baselines (symlinked) | `r55/r49_c1370/{type,global}/`, `table.csv`; `r55/r44_c1370` | ~20 min (4 min per centring; r44 6 min) |
| Fig 1e chromatin decoding AUROC (4,059 ENCODE peak sets) | `r26_chromatin_decodability.py` | CPU | store, peak store | `r55/r26/results.csv` | ~9-10 h (4.3-4.8 h) |
| Fig 1e held-out chr20-22 per-CpG correlation (validation, mask 0.5) | `run_masking_benchmark.py` + `unseen_loci_summary.py` | GPU, 3.8 h on A100 | store, TCGA h5 (15 GB), protocols | `outputs/ntv3_v2/unseen_chr20_22/` | v1: NTv3-pre 3 seeds, NTv3-post seed 17; v2: seed 17 |
| Fig 1e/4a skill in individual test samples | `run_masking_benchmark.py` (train, validation) then `ntv3v2_test_eval.py` (one test read) | GPU, 3.2-3.6 h train | same | `outputs/ntv3_v2/masking/`, `evaluation/test/` | v1: 3 seeds (17/42/97); v2: seed 17 |
Probes and fixed-fold analyses are deterministic (frozen chromosome folds, bootstrap seed 17): no seeds. Not prepared, with cost for the two v2 arms:
* **EPIC/CPTAC (R45, Fig 5e,f)**: `r45_cptac_eval.py probe|infer|analyze --arms ...` (its ARMS list is fixed in the script; frozen readers = the seed-17 runs of section 4; v1 used 3 seeds) needs a second
  extraction of the 65,000 R45 loci: **5,515 windows per variant, ~93% of the main extraction** (`--registry data/derived/r45_loci/r45_loci_all.parquet`, other --out), then GPU inference of the readers.
* **Layer sweep (Supp. Fig, NTv3-pre only)**: 51,016 CpGs = 3,085 windows at 1 Mb (52% of the main extraction) and per-layer hooks the extractor does not have (v1: `build_ntv3_layer_embeddings.py`); CPU probes `r17_layer_probe.py` afterwards.
* **Embedding split (Fig 4c, NTv3-post, 1 seed)**: `r26_step2_split.py --arm ntv3_v2_post` (CPU, PCA-512 + ridge on measured chromatin, ~1 h) then 2 evaluation-network runs (enc128, orth128) = ~7 h GPU.
* **Feature groups (Fig 4d, NTv3-post)**: part (a) CPU from the latent store; part (b) needs the model's 7,362 predicted tracks at the CpG rows (v1 `ntv3_post_functional_native`): this extractor does not write them.
  Decided 2026-12-09: written in the same pass, `--save-tracks` (section 0c); part (b) reads `ntv3_v2_post_tracks_1mb.h5`.
* After the test read (CPU, scripts recompute all arms, so give them the v2 root or `--extra-arms`): Fig 2d-f per-type skill / type prior (`r18_within_type_gain.py`), error anatomy, tables of `r36_caduceus_test_tables.py` (clone it).
* Supplementary (EWAS `scripts/ewas_v3/posthoc_foundation.py`, bioval, replication timing in r25, GSE90496 zero-shot): arms resolve through `embedding_eval.load_arm_specs` (registered); not prepared.
