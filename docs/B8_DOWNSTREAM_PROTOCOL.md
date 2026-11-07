# B8 downstream-utility analysis: PROTOCOL (pre-registered before any run)

Status: written 2026-10-11 BEFORE any downstream number was computed. Its sha256 is recorded in `outputs/b8_downstream/PROTOCOL_SHA256.txt` before the first run; the script refuses to run if the hash differs. Nothing here touches the frozen benchmark code, checkpoints, splits or results.

**Labelling: APPLIED / SUPPLEMENTARY analysis.** Per CLAUDE.md, downstream phenotype prediction is not a central objective of the benchmark. This analysis asks only whether the (already measured) reconstruction advantage of a locus representation carries to a downstream readout when most CpGs are missing. It does not change any primary claim, arm choice or panel.

## 1. Survey of candidate tasks and the selection (decided on feasibility, not on results; no result existed)

Hard constraints: (i) frozen `best.pt`, no retraining of the reconstruction model; (ii) VALIDATION patients only; never TCGA `evaluation/test`, never the GSE40279 test split (its one-shot test is consumed/locked; the 66 test subjects are never read); (iii) the same masking rule as the benchmark (panel 2048, observed count = 2048*(1-m), mask seed 17001).

| candidate | verdict | reason |
|---|---|---|
| TCGA tumour-type classification | NOT RUN | no tumour-type / sample-type label exists locally (`tcga_array_official_full.h5` has only patient barcodes + split; no clinical table; deriving project from the TSS code would rely on an unverified hand-made table). |
| TCGA cancer vs normal | NOT RUN | same: no sample-type field. |
| Phenotype classification on GSE42861 (RA, smoking) / GSE147221 (schizophrenia) | NOT RUN | no in-cohort checkpoints exist; the only available checkpoints for these blood cohorts would be the TCGA-trained ones, and the existing Experiment B shows TCGA->blood transfer is WORSE than the cohort prior (B_recalibrated MSE@0.9 0.00165-0.00168 vs cohort-prior MSE ~0.00142), so no representation effect could be read. Retraining is forbidden. |
| Imputation of CpGs absent from a lower-density array | covered by T1/T2 scenario S1 (clock sites entirely unobserved) | |
| Epigenetic clock on imputed profiles (GSE40279, age) | **RUN (T1)** | published clock coefficients are in the repo (`data/bio_annotations/*_clock_coefficients.parquet`); GSE40279 has in-cohort frozen checkpoints; age is the strongest methylation signal in blood, so signal is expected; validation = 66 subjects (unconsumed for downstream use). |
| EWAS-trait (age) recovery from imputed profiles | **RUN (T2)** | same checkpoints; tests whether locus-level age associations survive imputation. Low power (66 subjects); reported as exploratory. |
| Cell-type deconvolution / DMR recovery | NOT RUN | needs reference matrices / case-control cohorts with in-cohort checkpoints that do not exist; no label-free proxy is defensible. |

Consequence: only the GSE40279 panel arms with an in-cohort checkpoint can be evaluated. **4 of the 8 panel arms exist on GSE40279**: `cpgpt_large_locus`, `deepcpg_dna_locus`, `alphagenome_locus`, `enformer_latent_native` (the latter only if its 3 runs are complete with 120-epoch history at launch; otherwise excluded and stated). `ntv3_pre_latent_native`, `ntv3_post_latent_native`, `sei_latent_native`, `regulatory_raw2492` have no GSE40279 checkpoint (would require training = forbidden) and are therefore absent. Reference rows (not panel arms, labelled): `regulatory_histone_dnase` (SVD-256 compact reference) and `functional_annotations_pca` (legacy_sensitivity_control). All tasks are reported, including null results.

## 2. Data, split, arms

* Cohort GSE40279 matrix `data/derived/external_gse40279_v1/methylation.h5` (656 x 408,017). Rows from each run's `patient_split.npz`: `validation` (66) = evaluation subjects; `train` (524) = used only for (a) the run's own prior (already stored in the run), (b) fitting the train-fit clock C3 and (c) the train-truth age correlations of T2. The `test` key is never loaded.
* Checkpoints: `checkpoints/best.pt` of the 3 seeds (17, 42, 97) of each arm. Model rebuilt as `MaskedMethylomeReconstructor(raw_locus_dim, 256, 256, 256, 512)`. Imputed value = model prediction at the masked CpG. Inference only (`torch.no_grad`, fp32).
* Mean-baselines: **prior-fill** (masked CpG := the run's train-only prior, `sigmoid(prior_logit)`; this is also the "observed-only" baseline since observed CpGs are kept as measured and nothing else is imputed) and **oracle** (all CpGs true, no masking = upper bound).
* The prior is identical across arms (train-only), so prior-fill is arm-independent (computed once from the first run and asserted equal across runs within 1e-6).

## 3. Missingness scenarios (pre-set)

Mask fractions m in {0.5, 0.7, 0.9}. Observed context size n_obs = round(2048*(1-m)) = 1024 / 614 / 205 (as in the benchmark). R = 20 independent mask repetitions per subject and m. All masks derive from `np.random.default_rng([17001, row, round(m*1000), rep, scenario])`, independent of the arm and the seed, so arms are paired exactly.

* **S2 (primary): clock-site dropout.** Let K = clock CpG set present in the universe. Each K CpG is observed with probability (1-m) (exactly round((1-m)|K|) chosen at random, true value kept); the rest of the context is filled with random universe CpGs not in K, up to n_obs. All other K CpGs are missing and imputed. So a fraction m of the clock sites is missing, as in the request ("50-90% of CpGs missing").
* **S1 (secondary stress): clock sites entirely unobserved.** Context = n_obs random universe CpGs excluding K (in-distribution benchmark panel); every K CpG is imputed.

## 4. Task T1: epigenetic age clock on imputed profiles

* Clocks (each is applied to a profile = observed true betas for observed K CpGs + imputed betas for missing ones): 
  * **C1 (primary) Hannum published**: `hannum_clock_coefficients.parquet` (71 CpGs, native ids matched to the matrix through `source_cpg_idx`; 64 covered). Age = sum(coef*beta) over covered CpGs + 0 intercept term as stored (the file has no intercept; if the file lacks it, C1 is calibrated by a single affine map age = a + b*raw fitted on the 524 TRAIN subjects' true profiles, a and b then frozen and applied to all arms; this calibration is always applied and recorded, so C1 means "Hannum weights, train-calibrated affine"). The 7 uncovered CpGs are dropped (contribute nothing) in every arm including oracle; the affine calibration absorbs the constant.
  * **C2 (secondary) Horvath published** (353 CpGs, 344 covered): raw = 0.695507258 + sum(coef*beta); age = anti.trafo(raw) with adult.age 20 (x<0: 21*exp(x)-1; else 21*x+20); then the same train affine calibration (a, b) as C1 to remove cohort offset. Uncovered CpGs dropped (contribute nothing) in every arm.
  * **C3 (secondary) train-fit ridge clock**: RidgeCV (alphas 1e-3..1e3, 5-fold on train) on the TRAIN subjects' true betas over K = covered Hannum union Horvath CpGs; no val information. This is the only fully leakage-free clock (the published clocks were derived in part on GSE40279 itself, which includes the validation subjects; this does not favour any arm but is a declared caveat).
* **Endpoints (per arm, per m, per scenario)**: MAE of predicted vs chronological age (years) averaged over the 66 validation subjects and the R repeats; Pearson r (mean over repeats of the across-subject r); also clock fidelity MAE(imputed-clock, oracle-clock). Per seed and mean over the 3 seeds.
* **Primary endpoint**: C1, S2, MAE at m = 0.7, seed-mean. 
* **Primary contrasts** (paired, subject-level): delta = MAE(prior-fill) - MAE(arm) (positive: imputation helps), for each arm at m = 0.5 / 0.7 / 0.9; and arm-vs-arm delta = MAE(comparator) - MAE(arm) for {alphagenome_locus, enformer_latent_native} vs {cpgpt_large_locus, deepcpg_dna_locus} at m = 0.7. Uncertainty: paired bootstrap over the 66 subjects, 5,000 replicates, seed 17 (subject-level mean over repeats and seeds first; resampling subjects with replacement). 95% percentile CIs, **no multiplicity correction, no p-values, no equivalence margin; descriptive**. Seed-level results given separately.
* The oracle is the ceiling; prior-fill is the floor. Interpretation rule: an arm "shows benefit" over another only if its paired CI excludes 0; otherwise "no resolvable difference".

## 5. Task T2: age-EWAS recovery from imputed profiles (exploratory)

* Loci: K (Hannum union Horvath covered CpGs), under S2 masking. For each locus, the completed value (observed true or imputed) across the 66 validation subjects is correlated (Pearson) with chronological age; this "val-completed age-association vector" is compared with the TRAIN-truth age-association vector (Pearson r with age of the true betas of the 524 train subjects).
* Endpoint: Pearson correlation between the two vectors across loci (mean over repeats), and sign-agreement fraction among loci with |train r| >= 0.3. Oracle (true val betas), prior-fill, and arms; per m; bootstrap over subjects (recompute both from resampled subjects), 1,000 replicates, seed 17. Descriptive, power-limited (n = 66).

## 6. What would change the conclusion / honesty rules

* Every arm x task x m cell computed is written to the summary CSV; nothing is dropped. Failures are reported.
* If imputed clocks do not beat prior-fill, or arms are indistinguishable, that is reported as a null result.
* Not claimed: that any representation is clinically better; panel size 2048 and random contexts are a model-scoped scenario.
* Limitations declared in advance: single cohort (whole blood, n = 66 validation subjects); only 4/8 panel arms available; validation subjects were used for best-checkpoint selection (by reconstruction MSE, not by age); published clocks overlap in training with the cohort; arm-vs-arm reconstruction differences are about 2-8% in MSE, so downstream differences are expected to be small.

## 7. Implementation

`scripts/run_b8_downstream.py` (inference + analysis, new file), `scripts/make_b8_figure.py`, `tests/test_b8_downstream.py`. Outputs in `outputs/b8_downstream/`.

---

## AMENDMENT 1 (2026-10-11, decided BEFORE any downstream result was computed: T1 inference outputs exist for some arms but `analyze` has not been run and no MAE/r/association number was inspected)

Coordinator decision: primary tasks are (1) T1 epigenetic clock on imputed profiles (unchanged, section 4) and (2) EWAS-signal recovery using the 13 frozen EWAS-v3 candidate lists; (3) tumour-type / cancer-vs-normal classification on TCGA validation patients is a CONTROL; 450K->EPIC, DMR and deconvolution are dropped. Every task is compared against prior-fill and the observed-data upper bound.

* **T2 is REPLACED (section 5 superseded; the clock-locus variant is dropped and not computed).** T2 = EWAS-signal recovery on the 13 frozen EWAS-v3 `*_primary.npy` sets (`data/derived/ewas_v3/`, native ids mapped to the matrix through `source_cpg_idx`; sets are used as frozen, not re-selected). The 13 traits (BMI, T2D, HDL, RA, Crohn, ...) are NOT measured in GSE40279 (age/sex only), so no trait association can be computed there. Readouts that ARE defined in GSE40279 on these loci: for each set E (at most 2,000 loci sampled with `default_rng(17)` from the covered positives; fixed before any run): 
  * (a) **locus fidelity**: mean over E of the across-subject Pearson r between imputed and observed beta on the 66 validation subjects (MAC-PCC restricted to E);
  * (b) **age-association retained**: Pearson correlation, across the loci of E, between the age-association vector (Pearson r of beta with chronological age across the 66 subjects) of the imputed profile and that of the observed profile (the observed profile is the upper bound = 1 by construction).
  Scenario: S1-type (all E loci unobserved; context = n_obs random universe loci excluding the union of E sets and of K), m in {0.5, 0.7, 0.9}, R = 5 repeats, same paired RNG across arms. Prior-fill baseline: constant per locus, so (a) and (b) are 0 by convention (a constant carries no association). Bootstrap over subjects, 500 replicates, seed 17; descriptive, per-task and pooled over the 13 tasks (mean of task values, no category averages or win counts, as in EWAS-v3). Overlapping tasks (BMI/T2D/HDL/IHD) are not independent; flagged in the output.
  This is an adaptation: the original EWAS-v3 endpoint (probe AUROC of positives vs matched background from embeddings) is a property of the representation, not of an imputed profile, and is not recomputed here.
* **T3 control (TCGA tumour type / cancer-vs-normal): BLOCKED, not run.** `tcga_array_official_full.h5` contains only patient barcodes and the split; there is no tumour-type or sample-type table anywhere in the repo/data tree, and deriving labels from barcode site codes with an unverified table would not be a defensible label. Reported as a blocker; no substitute label is used. If a TCGA project/sample-type table is supplied, T3 can be added (validation patients only, patient-disjoint folds, macro-F1, 8 panel arms x 3 seeds, frozen TCGA checkpoints).
* Timing note on the enformer arm: its 3 GSE40279 runs were still training (no `history.json`) at launch, so by the rule "include only complete runs" it is run only if complete when the analysis is launched; otherwise it is reported as absent.
