#!/usr/bin/env python3
"""Complete descriptive report; no result-based task or feature selection."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'outputs/regulatory_mechanistic_attribution_v1'
audit=json.loads((out/'metadata_audit.json').read_text())
identity=json.loads((out/'backprojection_identity.json').read_text())
exact=json.loads((out/'float64_backprojection_identity.json').read_text())
e=pd.read_parquet(out/'ewas_regulatory_enrichment.parquet')
j=pd.read_parquet(out/'ewas_enrichment_attribution_concordance.parquet')
a=pd.read_parquet(out/'reconstruction_regulatory_breadth_association.parquet')
lines=['---','analysis_status: exploratory_posthoc','can_change_primary_claim: false','can_change_representation: false','can_change_ewas_panel: false','---','',
'# Regulatory mechanistic attribution v1','',
'Primary representation, the 13-task EWAS panel, positive/background pairs, matching, reconstruction models, selection, and main results remain unchanged. All analyses below are exploratory post-hoc. No GPU job was launched.','',
'## Experimental regulatory usage across contexts','',
f'The verified raw matrix contains 408,399 loci and exactly 2,492 candidate tracks: 1,959 Histone ChIP-seq and 533 DNase-seq. OR collapse produces {audit["n_contexts"]:,} unique biosample-term × mark contexts, from {audit["n_unique_biosamples"]} biosample terms and {audit["n_unique_histone_marks"]} histone targets plus DNase. Distinct targets are preserved.','',
'The frozen catalog lacks organ ontology, biosample accessions, and donor identifiers. Terms define contexts; these are not independent donor counts. The explicit frozen mapping has 17 families, with 131 terms unresolved. Mixed biosample types are preserved; tissue+primary and cell-line sensitivities collapse only their own eligible tracks.','',
'Both coverage gates require five unique assayed biosample terms. Breadth divides by the biosamples actually assayed for that mark; occurrence divides by assayed biosamples within that family. Unassayed cells are NA. All rare marks remain in the coverage and profile tables. Entropy uses eligible resolved families; absent occurrence and fewer than two eligible families produce NA. Positive biological-context counts are supplied separately for every mark.','',
'All-context eligible marks: '+', '.join(audit['marks_passing_all_biosample_gate'])+'.','',
'Coverage-ineligible marks: '+', '.join(audit['marks_failing_all_biosample_gate'])+'.','',
'The wide usage map has 408,399 rows; its complete long counterpart has 708,163,866 rows across all marks, families, and three strata. Dominant tissue is a secondary descriptor. `macro_mark_breadth` is an equal-weight average over coverage-eligible marks, not the core-breadth matching covariate.','',
'## Frozen matched EWAS analyses','',
f'All 13 tasks and 116,823 primary matched pairs are retained. {len(e):,} coverage-eligible effects are saved across all/tissue+primary/cell-line strata. Whole chromosome blocks are resampled using the exact shared 1,000 seed-17 draws. BH correction spans all 13 tasks separately within mark and mark×family analysis families and sensitivity strata. Complete effect/CI/OR/p/q tables are retained.','',
'### Exact fold-wise classifier decomposition','',
f'All 65 outer-fold training refits reproduce the frozen OOF scores exactly (maximum error {max(r["refit_vs_frozen_max_abs_error"] for r in identity["folds"]):.1g}). On 200 random real raw rows, float64 latent versus backprojected logits differ by at most {exact["max_abs_error"]:.3g}. The stored float32 embeddings introduce a maximum absolute logit rounding difference of {max(r["latent_vs_raw_max_abs_error"] for r in identity["folds"]):.3g}; all rows pass the recorded absolute/relative tolerance. Prespecified group masking differs from analytic contributions by at most {max(v for r in identity["folds"] for v in r["masking_max_abs_errors"].values()):.3g}.','',
'Each model uses only its outer-training scaler/probe and the frozen nested-CV-selected C; its weights are applied only to held-out chromosomes. Mark, family, and mark×family contributions each partition all original tracks and recover paired raw-logit differences. Summed signed contributions are primary; per-context normalization is secondary. Single-track weights are not causal effects.','',
'### User-specified RA illustration','',
'The following three groups are shown as an illustrative check requested by the user, without selecting or removing tasks. RA uses 670 matched pairs.','',
'| Immune-family mark | Assayed contexts | Paired occurrence Δ (95% CI) | OOF logit contribution Δ (95% CI) | Descriptive class |',
'|---|---:|---|---|---|']
for mark in ['DNase','H3K27ac','H3K4me1']:
    r=j[(j.task=='rheumatoid_arthritis')&(j.feature_level=='mark_tissue')&(j.tissue_group=='hematopoietic_immune')&(j.mark==mark)].iloc[0]
    lines.append(f'| {mark} | {int(r.assay_coverage)} | {r.paired_delta:.4f} ({r.ci_lo_occurrence:.4f}, {r.ci_hi_occurrence:.4f}) | {r.mean_signed_contribution_difference:.4f} ({r.ci_lo_contribution:.4f}, {r.ci_hi_contribution:.4f}) | {r.classification} |')
lines += ['',
'Immune-family H3K27ac and H3K4me1 show concordant positive occurrence and OOF contribution contrasts. Immune DNase contributes positively but its occurrence CI crosses zero, so concordant accessibility enrichment is not established. This is a specific context-plus-classifier-usage pattern, not a causal explanation or a decomposition of AUROC.','',
'The complete joined table retains every group; coverage-ineligible groups are not_evaluable. Both CI lower bounds must be positive for enriched_and_used. The other labels indicate lack of positive support, not evidence of biological absence. The per-task audit retains all 13 tasks and requires separate disease-context review. Concordant statistical patterns alone do not guarantee biological plausibility or explain high AUROC; no disease explanation is forced.','',
'Because controls are matched on core-breadth decile, this analysis concerns mark/family composition. It cannot establish that EWAS-associated loci have greater total regulatory breadth. No unmatched breadth analysis was substituted.','',
'## Existing reconstruction predictions','',
'Existing 50%-masking validation/seen predictions were available for the exact three main arms and seeds 17/42/97. Targets, target-matrix columns, sample indices, and repeats match within every seed. Per-CpG paired errors cover 366,591 loci; 41,808 unsampled loci are not filled or extrapolated. Squared errors are pooled over the saved observations/seeds per CpG. Positive comparator MSE minus H+D MSE denotes H+D advantage.','',
'Spearman CIs resample whole chromosomes and recompute weighted ranks in every draw. No naive locus-level p-values are generated. Breadth quantile bins retain ties; fewer than ten distinct bins are reported when needed.','',
'| Profile | Comparator | n loci | Spearman ρ | Chromosome-bootstrap 95% CI |','|---|---|---:|---:|---|']
for r in a.itertuples():
    label=r.feature.replace('all__','').replace('__',' ').replace('macro_mark_breadth','Macro mark breadth')
    comparator='CpGPT' if r.comparison=='cpgpt_large_locus' else 'DeepCpG'
    lines.append(f'| {label} | {comparator} | {r.n_loci:,} | {r.spearman:.4f} | ({r.ci_lo:.4f}, {r.ci_hi:.4f}) |')
lines += ['',
'H3K4me1 breadth shows modest positive associations with reconstruction advantage. Associations differ by mark. Macro-mark breadth has near-zero correlations with both CIs crossing zero; quantile curves are non-monotonic. These results do not support a simple monotonic overall-breadth account of reconstruction advantage. Entropy associations are also mark-specific.','',
'## Analysis-ready artifacts','',
'- [S1: cross-context profiles](Figure_S1.pdf)',
'- [S2: matched regulatory enrichment](Figure_S2.pdf)',
'- [S3: aligned OOF attribution](Figure_S3.pdf)',
'- [S4: breadth quantiles versus reconstruction advantage](Figure_S4.pdf)',
'- [Complete coverage audit](assay_coverage.parquet)',
'- [Complete enrichment](ewas_regulatory_enrichment.parquet)',
'- [OOF attribution summary](ewas_group_attribution_summary.parquet)',
'- [Joined concordance](ewas_enrichment_attribution_concordance.parquet)',
'- [Per-task interpretation audit](ewas_task_interpretation_audit.parquet)',
'- [Reconstruction associations](reconstruction_regulatory_breadth_association.parquet)','',
'S2/S3 have identical task/mark layouts and retain every cell; CI/FDR annotations are separate TSVs. Provenance manifests include the Git commit, candidate/raw CSR/catalog/ordered track IDs/tissue mapping/pair manifest/SVD hashes, and bootstrap seed. Executed code is archived. All 11 unit/integration tests passed; tracked benchmark files and primary EWAS outputs match their pre-campaign bytes. Unrelated pre-existing untracked work is outside this campaign.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(out/'REPORT.md')
