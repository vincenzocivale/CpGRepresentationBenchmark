# Frozen disease-context review

Analysis status: `exploratory_posthoc`. `can_change_primary_claim`,
`can_change_representation`, and `can_change_ewas_panel` are all `false`.

This campaign reviews existing mechanistic results; it fits no models and runs no
new association analyses. Its protocol was frozen before the new literature
searches, with numerical results already available. This is not prospective
preregistration.

Inputs and rules:

- Complete frozen `ewas_enrichment_attribution_concordance.parquet`.
- All 13 tasks from `configs/ewas_v3/main_trait_panel.yaml`.
- Top 3 `enriched_and_used` mark×family groups per task by absolute summed OOF
  contribution, lexical mark/family ties; unresolved groups retain their rank.
- No selection by q, AUROC, literature support, or disease plausibility.
- Two targeted searches per resolved group, followed by verification of identified
  publications. This is a bounded review, not an exhaustive systematic review.
- Original frozen EWAS source publications cannot count as independent support.

The exact selection and protocol hashes are retained in
`outputs/regulatory_mechanistic_attribution_v1/disease_context_review_v1/selection.manifest.json`.
Manually auditable judgments and verified source metadata are in
`configs/regulatory_mechanistic_attribution_v1/disease_context_review_v1/evidence_review.yaml`.

Rebuild the tables, report, protection checks, and per-artifact manifests:

```bash
python scripts/regulatory_mechanistic_attribution_v1/disease_context_review_v1/run_validation.py
```

The launcher and report scripts enforce affinity to at most two CPUs and set
BLAS/OpenMP/NumExpr/Arrow thread limits before importing numerical libraries.
Validation runs at nice priority 10; its children inherit the CPU affinity.

The report contains every fixed group, occurrence and contribution CIs, coverage,
source EWAS tissue, independent bibliography, support grade, and limitations.
Machine-readable tables preserve the original effect-size fields, including q.
Each artifact has inherited candidate/CSR/catalog/mapping/pair/SVD provenance and
review-specific hashes. The protection check covers 1,443 pre-existing files.

**Matching discrepancy:** the actual frozen primary panel specifies chromosome ×
Infinium-type matching, not core-breadth matching. The new report explicitly
corrects the unsupported premise in the earlier mechanistic report while leaving
all existing benchmark and campaign files unchanged. These results cannot be
described as disease-specific chromatin composition at equal global breadth.

Strong literature support is compatibility at the regulatory-program level. It
does not validate the same CpGs, the trained classifier, disease-state chromatin
direction, or a causal mechanism. Reuse of public ENCODE/Roadmap annotations is
recorded separately from independence of disease/genetic cohorts.
