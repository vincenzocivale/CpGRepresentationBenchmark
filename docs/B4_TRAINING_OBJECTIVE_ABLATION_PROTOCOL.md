# B4 - Controlled ablation of the training objective (pre-registration)

Status: written 2026-10-11 BEFORE any Level 0 / Level 1 run. SHA-256 of this file is recorded in
`outputs/b4_training_objective/PREREG.sha256` immediately after writing. Later edits are only allowed as dated
"Amendments" at the bottom (never in place), and each amendment is reported in the final report.

Question: does functional supervision (causally) reshape the NTv3-pre representation into something like NTv3-post
for TCGA methylation reconstruction, or is the pre->post gain due to extra training, data, species mix, or multi-task regularisation?
Observed (validation, mask 0.50, all loci, 3 decoder seeds): MSE NTv3-pre 0.0190, NTv3-post 0.0142, prior 0.0236.

## 0. Feasibility and compute budget (measured 2026-10-11, hal, shared A100-40GB, ~22 GB free)

| Item | Finding |
|---|---|
| Checkpoint | `InstaDeepAI/NTv3_650M_pre` cached locally (2.5 GB, 651.8 M params, fp32), custom code `InstaDeepAI/ntv3_base_model` cached. Licence: InstaDeep Open Model Licence v1.0 (non-commercial research; derived weights are for this research use only and are NOT to be redistributed). |
| Continued training possible? | YES. The local pre-trained module has the MLM head (`core.lm_head`), accepts `input_ids`, returns `embeddings_deconv_7` (B,L,1536). Mask token id 2. No official training code or optimizer state: MLM continuation is re-implemented (15% masking, 80/10/10), so "continued MLM" is NOT identical to the original recipe (unknown hyper-parameters). |
| Memory | full fine-tune, bf16 autocast, fp32 master weights, AdamW: ~10.3 GB peak at (B=1, L=16384) or (B=2, L=8192). Fits next to other jobs only with micro-batch 1. |
| Speed (measured, contended GPU) | train step (B=1, L=16384): 0.27 s; inference L=65536 bf16: 0.26 s/window |
| Target data | NO genome-wide bigWig tracks are local. Available: ENCODE replicated peak BEDs (binary) for 4,165 experiments (1,959 histone + 533 DNase = raw2492; 1,673 TF). So Level-1 targets are binary peak occupancy at 128 bp bins (the NTv3 transformer token scale). No CAGE/RNA targets are available locally -> composition arm "CAGE/RNA only" CANNOT be run. No WGBS genome-wide targets locally -> arm F not run. |
| Extraction cost per backbone | 47,614 windows of 65,536 bp x 0.26 s = ~3.4 h GPU (forward only). Forward + reverse-complement averaging would double it to ~7 h. |
| Decoder cost | 120 epochs, ~2.5 h per run, ~1-3 GB GPU, several can run concurrently. |

Full user plan (A-F, E with 4 composition + 4 doses x draws, >=3 backbones per arm, 3 decoder seeds, RC averaging, per-layer) would need
~(4 + 8) arms x 3 backbones x (4 h backbone + 3 x 2.5 h decoders) ~ 400 GPU-hours: NOT feasible in one session on a shared server.
Honest scaled-down design actually pre-registered here:

| Element | Plan (user) | Pre-registered scaled version |
|---|---|---|
| Training budget | not specified | 1,000 optimizer steps, effective batch 8 windows x 16,384 bp (=131 kb/step, ~131 Mbp = ~4% of one genome pass). Orders of magnitude below NTv3-post. Result applies to this short-continuation regime only. |
| Arms (core) | A,B,C,D | A,B,C,D x 3 backbone seeds (101,102,103), priority order seed 101 first, then 102, 103 |
| Arm E | composition + dose, multiple draws | one backbone seed (101): dose 10% and 25% and 50% (1 random draw each), composition histone-only, DNase-only, TF-only; CAGE/RNA not possible. Extra draws / seeds only if time permits. Exploratory, not confirmatory. |
| Arm F | optional | NOT RUN (no local WGBS tracks; methylation targets absent from every arm) |
| Species | human-only | human-only (hg38 autosomes) in every arm |
| Extraction | mean of fwd and RC | FORWARD ONLY (deviation: 2x cost; also keeps the pipeline identical to the frozen NTv3-pre/post stores used as anchors). Same layer (final deconv-tower output), same 65,536 bp window / 24,576 bp read region, 1 bp at the cytosine, no pooling, bf16 autocast (the frozen anchor stores used fp32; numeric equivalence checked on a 5,000-CpG subset, reported). |
| Per-layer analysis | if possible | NOT RUN |
| Level 1 replication unit | backbone (3) x decoder (17/42/97) | same, for A-D. A decoder-seed is nested in backbone. |

## 1. Chromosome hold-out and leakage rules (all arms, Level 0 and 1)
* Hold-out chromosomes for ALL functional/sequence-derived target training: chr8, chr9. Windows on chr8/9 may enter MLM (sequence) in Level 1 (same windows in every arm); their target-loss weight is zero in every arm.
* Level 0 adapters are trained only on CpGs outside chr8/9.
* The downstream decoder is trained exactly as in the frozen benchmark (all loci, the backbone/adapter never sees methylation); the representation of chr8/9 CpGs has never been optimised against functional targets there.
* No methylation/WGBS or TCGA-sample-derived target enters any arm. ENCODE tracks include cancer cell lines and normal tissues of TCGA organs (A9 report): sensitivity arm `B_S1` (arm B with the 351 tracks of 71 cancer-derived-biosample lines excluded, flags `A9_track_flags_draft.csv` column `excl_cancer`, heuristic, uncurated; frozen copy in `outputs/b4_training_objective/track_flags.csv`) is run for backbone seed 101 only if time permits.
* TCGA test, `evaluation/test`, GSE40279 test are NOT read. All evaluation is `patient_view: validation` with `require_patient_view: validation`.

## 2. Level 0 (frozen NTv3-pre + MLP adapter)
Input: frozen `ntv3_pre_latent_native` (1536-d, 408,399 CpGs). Adapter: Linear(1536,512)-GELU-Linear(512,K); the 512-d post-GELU hidden layer is the new embedding (all CpGs, incl. chr8/9). AdamW lr 1e-3, wd 1e-4, batch 4096, 30 epochs (cosine, 1 warm-up epoch), BCE with logits, seed 17, identical for all arms. Training rows = CpGs outside chr8/9 (92% of loci).
Arms (K=2,492 channels for all trained arms):
* `l0_func`: true raw2492 occupancy at the CpG (columns verified against peak files).
* `l0_perm`: same targets, rows jointly permuted among training CpGs (breaks sequence-label link, keeps marginals and track co-occurrence).
* `l0_shift`: per-track circular shift along the CpG order within each chromosome (breaks sequence-label link, keeps autocorrelation/sparsity).
* `l0_seq`: sequence-derived binary channels (local GC, CpG density, repeat fraction [soft-masked FASTA], log TSS distance [GENCODE 47], each smoothed at 9 scales, thresholded so that channel c matches the prevalence of real track c on training CpGs; random direction).
* `l0_rand`: same adapter, random init, 0 steps.
Reference arms (already exist, not re-run): `ntv3_pre_latent_native`, `ntv3_post_latent_native`, `regulatory_raw2492`.
Sanity (not an endpoint): held-out-chromosome mean AUROC of `l0_func` on true targets, by assay (Fig. 2 link).
Replication: one adapter seed (17), 3 decoder seeds -> the adapter seed is NOT replicated at Level 0 (limitation).

## 3. Level 1 (continued training of the backbone)
Common to every arm and backbone seed s: same sampled windows (positions drawn from hg38 chr1-22 autosomes with a generator seeded by s, window 16,384 bp, resampled if >25% N), same MLM masks, same optimizer (AdamW lr 1e-5, betas 0.9/0.95, wd 0.01, 5% linear warm-up then cosine to 10%, grad-clip 1.0), same head architecture (LayerNorm(1536)->Linear(1536,K) on 128-bp mean-pooled final-deconv embedding; K=2,492 in A-D), same steps, bf16 autocast.
Loss = CE_MLM + lambda * BCE_targets(mean over bins and channels), computed only on non-held-out chromosomes. lambda is calibrated ONCE, before any downstream metric exists, by matching the backbone-gradient norm of the target loss to that of MLM on 20 windows at step 0 (arm B targets), then FIXED for B, C, D, E and recorded. Arm A: same head present, lambda = 0.
Arms: A MLM only; B MLM + true raw2492 targets; C MLM + per-track circular shift (independent uniform shift in [1 Mb, chrom length) per track x chromosome, seeded; applied along the genome on the 128-bp bin grid); D MLM + 2,492 sequence-derived channels (same generator as `l0_seq` on the bin grid, prevalence-matched to real genome-wide prevalences on the training chromosomes); E subsets (see section 0).
Extraction (identical for all arms): see section 0. Registered as representation arms `b4_<arm>_bs<seed>` (canonical /cpg_idx int64 + /embedding float16).
Downstream: frozen masking benchmark config (copy of `ntv3_pre_latent__seed*.yaml`, only `representation` and output root change; seeds 17/42/97; 120 epochs; validation patients only).

## 4. Pre-declared primary endpoint (and only primary)
Mask fraction 0.50, validation patients, restricted to evaluated entries whose CpG lies on chr8 or chr9, MSE difference:
* P1 = MSE(B) - MSE(A), P2 = MSE(B) - MSE(C), per backbone seed: decoder-seed-averaged paired difference with 95% crossed patient x 1 Mb block bootstrap (`encode_atlas/statistics.py::paired_bootstrap`, 2000 reps, seed 17, blocks restricted to chr8/9) ; across backbones: mean difference with 95% t-interval (df = n_backbone-1) (if <3 backbones complete, the claim is not evaluated and only descriptive values are reported).
* Level 0 analogue (descriptive, not the headline): `l0_func` - `l0_perm`, `l0_func` - `l0_shift`, `l0_func` - `l0_seq`, `l0_func` - `l0_rand`, same statistic.
Equivalence band ("~"): |delta MSE| < 0.0005 (about 10% of the observed pre->post gap 0.0048 and >10x the decoder-seed SD ~0.00004).
Claim "functional supervision helps": P1 < 0 and P2 < 0 with the t-interval excluding 0 AND every backbone's own bootstrap CI excluding 0 (same sign), and C within the equivalence band of A.
Everything else (other masks, all-chromosome MSE, seen-chromosome MSE, MAE/PCC, dose, composition, B_S1, probes) is SECONDARY / exploratory. Fraction of the pre->post gap recovered = (MSE(A)-MSE(B)) / (MSE(pre_anchor)-MSE(post_anchor)) on the same chr8/9 subset (secondary).
Seen-chromosome (all other chromosomes) results are reported separately beside the chr8/9 results.

## 5. Interpretation table (pre-registered)
| Pattern (chr8/9, mask 0.50) | Reading |
|---|---|
| B < A and B < C, C ~ A | Functional supervision (true sequence-label correspondence) helps: causal claim |
| B ~ A | Gain of NTv3-post is due to extra training / data / species, not to the supervision (at this budget) |
| B ~ C < A | Multi-task regularisation / any structured auxiliary signal, not the biology |
| B ~ D < A | Any (non-functional) supervision suffices |
| Monotone dose-response in E (10<25<50<100% tracks) | extra causal evidence (exploratory, 1 backbone) |
| histone > DNase > TF composition ordering | consistent with the atlas ablation of Fig. 2 (exploratory) |
Patterns outside the table are reported as such, without forcing a row. A null at this short budget does NOT refute the hypothesis for NTv3-post-scale training.

## 6. Code, tests, outputs
New files only: `src/cpg_repr_benchmark/b4/` (targets, sequence features, shifts, adapter, MLM+targets trainer, extraction wrapper), `scripts/b4_*.py`, `tests/test_b4_*.py` (synthetic). Outputs under `outputs/b4_training_objective/`. No change to the frozen model/loss/splits/budget. Nothing is committed. Backbone checkpoints are kept on hal only (research use; licence).

## Amendments
(none yet)

### Amendment 1 (2026-10-11, before any Level 1 backbone was trained or extracted; no downstream metric of any Level 1 arm existed)
* Numerics: the NTv3 config compute dtypes are fp32 (autocast disabled inside the model), so "bf16 autocast" was not effective; training AND extraction use the config compute dtypes set to bfloat16 (fp32 weights). Measured on 3 x 65,536 bp windows vs fp32 (TF32 off): per-position cosine mean 0.99986, 1st percentile 0.99988, rare outlier positions down to 0.16. Extraction time falls to ~1.9 h/backbone. The pre/post anchor stores remain the original fp32 extractions.
* lambda calibration at step 0 was ill-posed (random head gives ~0 gradient to the backbone). Amended rule: a head-only warm-up (backbone frozen, 200 windows seeded by seed+5, Adam 1e-3, same for every arm with targets) precedes both calibration and training; lambda = (mean backbone gradient norm of MLM) / (mean backbone gradient norm of the target BCE) on 18 non-held-out windows, arm B, seed 101, after warm-up: lambda = 2013.96 (`outputs/b4_training_objective/lambda.json`); fixed for B, C, D, E, B_S1. Head bias initialised to logit of training-chromosome prevalence.
* Windows containing >25% N are rejected and redrawn from the same seeded stream (identical across arms).
* Seeds 102 and 103 are executed on the remote hosts kingkong / dune (user authorised), seed 101 on hal; code and data are byte-identical copies, results copied back and sha256-verified; decoders run on hal.
* Sequence-derived controls use RepeatMasker (UCSC hg38 rmsk copy at /data2/gmattei/Tools/SVhawkeye-master/database/hg38/hg38_rmsk.bed.gz; the FASTA is not soft-masked) and GENCODE v47 table TSS.
