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

## 1. GPU extraction (any machine with >= 40 GB free GPU memory; see the table in the report)
Bundle on hal: `/data2/home/vcivale/bundles/ntv3v2_r55/` (code.tar.gz, hg38.fa.gz 0.9 GB, hg38.fa.fai, array_cpg_map.parquet 8 MB, hf_models.tar 5.4 GB, SHA256SUMS, setup.sh).
Copy it (machines that cannot reach hal: through the iMac), then on the GPU machine:
```
bash setup.sh                      # checks sha256, unpacks into ~/ntv3v2_r55, venv + pins (PIP=0 to reuse an env; install the torch wheel that matches the GPU), runs the tests + a dry run
cd ~/ntv3v2_r55; export PYTHONPATH=$PWD/src HF_HOME=$PWD/hf HF_HUB_OFFLINE=1
# smoke (3 windows, ~1.5 min on a free GPU): check "first batch done; peak {gpu_mem_gb ...}" and n_motif_mismatch 0
python scripts/build_ntv3_post_embedding.py --variant v2_post --first-windows 3 --out /tmp/smoke_v2_post.h5 --dtype float32
# full runs, one after the other (the machine's own GPU lock if it has one)
python scripts/build_ntv3_post_embedding.py --variant v2_post --out data/cache/representations/ntv3_v2_post_latent_1mb.h5 --dtype float32 --min-free-mib 36000 2>&1 | tee ntv3_v2_post.log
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
Wiring of a-e and g was run in `--smoke` mode on 20,000 CpGs with a dummy store (all pass; numbers meaningless). r49 `--arms/--table-only` was only checked with `--help`.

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

## 6. Inventory (what consumes the v1 NTv3 arms in the paper)
See the table in the project lead's report; one-line summary per row = script, CPU/GPU, runtime for the two arms, new folder. Re-run of other arms: none.
