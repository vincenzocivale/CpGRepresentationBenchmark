# Exploratory post-hoc regulatory mechanism campaign

`regulatory_mechanistic_attribution_v1` is isolated from representation selection,
the frozen 13-task EWAS-v3 panel, matching, positive sets, reconstruction training,
and primary results. All manifests and data outputs carry `analysis_status:
exploratory_posthoc` and the three `can_change_*: false` flags.

Run using the benchmark Python environment:

```sh
python scripts/regulatory_mechanistic_attribution_v1/run.py metadata
python scripts/regulatory_mechanistic_attribution_v1/run.py profiles
python scripts/regulatory_mechanistic_attribution_v1/run.py enrichment
python scripts/regulatory_mechanistic_attribution_v1/run.py attribution
python scripts/regulatory_mechanistic_attribution_v1/verify_float64_identity.py
python scripts/regulatory_mechanistic_attribution_v1/run.py concordance
python scripts/regulatory_mechanistic_attribution_v1/run.py reconstruction-audit
python scripts/regulatory_mechanistic_attribution_v1/run.py reconstruction
python scripts/regulatory_mechanistic_attribution_v1/run.py figures
```

Inspect `metadata_audit.json` and `assay_coverage.parquet` before enrichment;
inspect the enrichment manifest before attribution; inspect
`backprojection_identity.json` before concordance or biological interpretation.
The frozen configuration and tissue mapping are byte-immutable on resume.
Input hashes and stage output hashes are recorded. The SVD compressor supplies
ordered track IDs and CSR columns; the catalog is looked up by track ID and
column identity is separately verified. No catalog filtering selects features.
Only `cpg_idx`, `track_indptr`, and `track_indices` are read from the raw functional
store. All 408,399 loci remain in the wide and long profiles.

## Metadata limitations and denominators

The frozen catalog has no organ ontology, donor IDs, or biosample accessions.
Contexts are **biosample-term × canonical ENCODE target**, not donor replicates.
Distinct histone targets, including H2AFZ and H3F3A, remain separate. DNase is
canonicalized to `DNase`. OR collapse removes multiple tracks/experiments for
one term/mark. Biosample type remains track metadata: a term may have multiple
types; sensitivities OR-collapse only the tracks of their specified types.
No opaque cell line is assigned an inferred organ. The explicit mapping was
created before computing EWAS effects; ambiguous terms are `other_unresolved`.

Both mark and tissue×mark coverage gates require five unique assayed terms,
independently within all, tissue+primary, and cell-line strata. Rare marks and
failed tissue cells remain in the complete coverage and occurrence reports.
No-assay cells are NA, never zero. Assayed but peak-absent cells are zero.
Entropy uses covered, resolved tissue families only. Zero occurrence, fewer
than two eligible groups, or no coverage produces NA entropy. Dominant tissue
is secondary, based on the same coverage-filtered profile. The macro breadth is
an unweighted mean over eligible marks, and is not the core-breadth matching
covariate. Wide-column names encode stratum, mark, metric, and optionally tissue.

## Paired effects and exact classifier decomposition

The campaign reads only the primary p<1e-4 main-matching pairs of the frozen
EWAS-v3 13-task panel. Chromosome bootstrap uses the exact 1,000 frozen seed-17
draws, resamples whole pairs, and produces percentile CIs. Bootstrap p-values
are secondary; BH families span all 13 tasks separately for mark and mark×tissue
levels, within each prespecified sensitivity stratum. Complete eligible results
are saved; coverage-ineligible cells are available in the coverage manifest.
Discordant-pair OR applies 0.5 only when a discordant cell is zero; bootstrap
replicate corrections are reported separately. No discordance is flagged as
unestimable even though its corrected numerical OR is 1.

EWAS-v3 checkpoint C values were selected by the frozen nested CV with separate
inner-training scalers. Attribution refits each **outer-training** scaler and
probe at that checkpoint's selected C, using the identical float64 scaling,
L2/lbfgs model, seed, max_iter and row order. The campaign verifies all held-out
scores against the original checkpoint (1e-9 tolerance). It never fits a model
on all loci. Exact backprojection uses `w = V.T @ (beta / sigma)` and
`b_raw = b - mu @ (beta / sigma)`. Algebraic identity is float64 exact; comparisons
to the stored float32 candidate embedding allow atol=rtol=2e-5. Group masking
uses float64 raw re-projection and frozen scaler/probe, with 1e-10 tolerance.
Mark, tissue, and mark×tissue groups each partition all tracks; their contributions
recover every paired logit difference. Normalization per term/mark context is
secondary; the sum is the primary logit decomposition.

Joined labels require both occurrence and contribution CI lower bounds to be
positive for `enriched_and_used`. Other labels describe missing positive support,
not evidence of biological absence. Coverage-ineligible groups are
`not_evaluable`. Tissue-only attribution is retained but occurrence macro tissue
summaries are not implemented. Do not infer total EWAS breadth enrichment from
breadth-matched controls, causal mechanisms, or single-track importance. A strong
interpretation needs a specific regulatory context, a concordant OOF contribution,
and separately supported disease plausibility. A high-AUROC task without a
concordant interpretable pattern must be reported as such.

## Reconstruction

Read-only audit checks saved 50%-masking validation/seen predictions of the main
three arms and seeds 17/42/97. Every target, target-matrix column, sample index,
and repeat must agree within a seed. The methylation store's explicit CpG ID
array maps matrix columns to loci. Paired squared errors are pooled across
available observations/seeds per CpG; loci without sampled predictions are
reported rather than filled. Positive MSE comparator minus H+D means an H+D
advantage. Spearman CIs use whole-chromosome bootstrap with ranks recomputed
under each bootstrap weight. No naive locus-level p-values are generated.
Breadth quantile cutpoints retain ties (there can be fewer than ten distinct
bins). Plots use chromosome-bootstrap mean-difference CIs. No GPU jobs launch.

## Verification

```sh
python -m pytest -q tests/test_regulatory_mechanistic_attribution.py
RUN_MECHANISTIC_INTEGRATION=1 python -m pytest -q tests/test_regulatory_mechanistic_attribution.py
```

Synthetic tests check OR collapse, denominators, zero/NA semantics, frozen mapping,
exact projection, exhaustive group decomposition, and seeded paired bootstrap.
Integration verifies real candidate hashes/order, all loci, random-row projection,
all frozen task pairs, and the resulting stage artifacts. Tracked benchmark files and explicit primary EWAS outputs
are monitored against their pre-campaign worktree bytes, including pre-existing
user edits, rather than reset to HEAD. Pre-existing untracked development is
outside this guard and is never modified by the campaign.

Finish with `python scripts/regulatory_mechanistic_attribution_v1/finalize.py`.
This verifies completed stage hashes and attaches an individual provenance
manifest to every artifact, including sparse matrices, fold weights, and figures.
The recorded integration-test source hash must still agree. The exact sources
executed by each stage are archived so uncommitted campaign code is auditable
alongside the recorded base Git commit.
