# Genomic-context decodability (`genomic_context_decodability_v1`)

Paper section title: **Regulatory embeddings encode genomic context without explicit genomic annotations.**

**Status of the claim.** This is a *representation characterization* (genomic-context decodability), **not** an independent
biological validation. The Histone+DNase tracks contain no island / gene-region / TSS labels, but they are biologically
correlated with these properties (H3K4me3 and DNase at promoters and islands, H3K36me3 over exons/transcribed bodies, …),
so a positive result says "this context is linearly recoverable from the locus embedding", not "the embedding is
biologically validated".

## Arms
Main: `regulatory_histone_dnase_v1` (256D), `cpgpt_large_locus` (512D), `deepcpg_dna_locus` (128D).
Supplementary only: `functional_annotations_pca` — its input contains the island/shore/shelf, gene-region and TSS-distance
labels as dense columns (dense cols 0-3, 4-7, 17), so decoding them is circular for that arm.
Stores, sha256 and dims come from `configs/experiments/regulatory_confirmation_matrix/matrix.yaml`
(loader: `bioval_v2_launch.embedding_eval`). Nothing is re-optimised; every arm is `native_frozen`.

## Endpoints (labels are never inputs of the main arms)
| Endpoint | Label (source) | Probe | Primary | Secondary |
|---|---|---|---|---|
| `cpg_context` | island / shore (≤2 kb) / shelf (2–4 kb) / open sea — UCSC cpgIslandExt hg38 (`covariates/universe_covariates.parquet:context`) | multinomial `LogisticRegression(C=1, class_weight="balanced")`, no tuning | macro one-vs-rest AUROC | macro-F1, confusion matrix |
| `gene_region` | promoter / exon / intron / intergenic — GENCODE v50 (one-hot dense cols 4-7 of `reference_functional_features_tcga_array_all_v1_cpgidx_fixed.h5`, argmax; verified one-hot over the whole universe) | same | macro one-vs-rest AUROC | macro-F1, confusion matrix |
| `tss_distance` | `log10(1 + bp)` to the nearest GENCODE v50 TSS (`covariates:tss_dist`), continuous, **not binned** | `Ridge`, α ∈ {1, 10, 1e2, 1e3, 1e4} chosen only by inner chromosome-blocked CV (leave-one-training-fold-out) | pooled OOF Spearman ρ | R², MAE |

## Evaluation
* One locus universe for all arms: the 408,399 bioval-v2 array loci. Loci missing from a store raise (no per-arm
  intersection). **All-zero embedding rows are kept** (849 for Histone+DNase, 0 for the others) — unlike the bioval-v2 cosine
  endpoints, no zero-locus union is dropped.
* Frozen 5-fold chromosome-blocked folds (`chromosome_blocked_folds(chr1..22, 5, seed=17)`), identical for every arm and
  endpoint. `StandardScaler` statistics are computed on training chromosomes only (inside the outer loop; the ridge inner
  loop reuses the outer-train scaler, as in the bioval-v2 probes).
* Statistics: predictions pooled over the 5 test folds; 95% percentile CI by chromosome-block bootstrap
  (22 blocks, **B = 2000**, seed 17, one shared draw table so every arm sees the same resampled chromosomes);
  paired contrasts Δ = Histone+DNase − comparator on the same replicates, two-sided bootstrap p with Holm correction over
  the 6 primary main-arm contrasts (3 endpoints × 2 comparators). Contrasts against the legacy arm are reported
  descriptively and excluded from Holm.
* Caveat to state in the paper: the Histone+DNase SVD was fitted unsupervised on chr1–19 tracks (chr20–22 only transformed);
  probes are chromosome-blocked, but the SVD basis is not refit per fold. It uses no genomic-context labels.
  The macro-F1 uses the argmax of balanced-class probabilities; AUROC (rank-based) is the primary because it is threshold-free.

## Reproduce
```bash
for a in regulatory_histone_dnase_v1 cpgpt_large_locus deepcpg_dna_locus; do
  python scripts/run_genomic_context_decodability.py fit --arm $a; done
python scripts/run_genomic_context_decodability.py fit --arm functional_annotations_pca   # supplementary
python scripts/run_genomic_context_decodability.py analyze
python scripts/run_genomic_context_decodability.py figure
```
Outputs under `outputs/genomic_context_decodability_v1/`: `results.json`, `summary.csv`, `contrasts.csv`, `replicates.npz`,
`oof/*.npz|json` (pooled OOF predictions + run identity), `fig_genomic_context_decodability.{pdf,png}` (main, 3 bar panels; also copied to `paper/figures/fig5_genomic_context.*`, same style as fig2_biology),
`figS_genomic_context_confusion.*`. Functional PCA is excluded from all figures (analysis arm only).
Tests: `tests/test_genomic_context_decodability.py` (synthetic).
