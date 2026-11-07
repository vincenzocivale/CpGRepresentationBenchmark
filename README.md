# CpGRepresentationBenchmark

Controlled benchmark of **patient-agnostic CpG locus representations** for methylation modeling.

**Framing note (repo pruned to the 3 definitive experiments; pre-cleanup tag `legacy-pre-cleanup-2026-10-06`):** `functional_annotations_pca` (PCA/SVD of the ENCODE functional-annotation store) is the *discovery* representation, not necessarily the final method. The scientific objective is to develop a patient-independent, interpretable CpG-locus representation grounded in experimental functional/regulatory evidence and to test whether it captures methylation and regulatory properties better than sequence-based and foundation-model locus embeddings. This benchmark is the evaluation instrument; downstream phenotype prediction is not a central objective. Genomic context (CpG island/shore/shelf, gene region, cCRE class, TSS distance) is part of the functional input, so recovering it is a sanity check, not independent validation.

**Baseline policy (from 2026-10-07):** the reference regulatory representation is **Histone+DNase raw (2,492 binary ENCODE tracks, no PCA/SVD)**, arm id `regulatory_raw2492` (`configs/posthoc/dimcontrol_arms.yaml`). Histone+DNase SVD-256 remains the compact variant that produced all frozen results (TCGA masking, GSE40279, bioval v2, EWAS v3); those results are not re-labelled or re-run. New experiments use the raw arm; it was selected after seeing post-hoc EWAS/bioval results (raw +0.024 AUROC vs SVD-256 on EWAS, 9/13 tasks, no gain on FANTOM5/genomic context), and its reconstruction runs (TCGA, GSE40279) are deliberately not executed: the reconstruction figure keeps SVD-256. See `docs/POSTHOC_ALPHAGENOME_REPORT.md` section 4.

The primary question is whether a CpG representation derived from reference-genome functional annotations is more useful than locus representations extracted from genomic or methylation foundation models. The benchmark is **representation-controlled**: the downstream model is fixed and only the patient-agnostic CpG representation changes.

Every representation reports under a single `native_frozen` track: the CpG/locus embedding
exactly as extracted from the published model or checkpoint, optionally compacted with an
unsupervised transform (e.g. PCA/SVD over the raw ENCODE functional-annotation feature store —
see `scripts/build_functional_pca_embedding.py`). No representation is re-optimized against a
methylation objective before being benchmarked.

The benchmark reports two axes per representation: the masking-reconstruction benchmark (computational
justification — see `docs/BENCHMARK_V2.md`) and bio-validation of the CpG-locus embedding against
held-out annotations (known CpG sets, clock coefficients, conservation; genomic context is a functional input, not independent validation; see `docs/EMBEDDING_EVALUATION.md`). Downstream phenotype-task
probing (age/disease prediction from a patient embedding) was dropped; see git history if needed again.

## ENCODE feature attribution

The resumable biological attribution campaign decomposes the functional representation
into original ENCODE assays, targets, biosamples and dense annotations. It includes
derived-feature-safe ablations, chromosome-blocked probes, tissue profiles, redundancy
controls and paired reconstruction analysis. See [ENCODE_ATTRIBUTION.md](docs/ENCODE_ATTRIBUTION.md),
the [completed focused results and paper decisions](docs/ENCODE_RESULTS_2026-09-29.md),
the [follow-up results and completion audit](docs/ENCODE_FOLLOWUP_RESULTS_2026-10-02.md),
and `configs/encode_atlas.yaml`; launch with `python scripts/run_encode_atlas.py pipeline`.

## Map

- [`scripts/README.md`](scripts/README.md): index of the ~90 flat scripts and subfolders, by purpose, with the paper-critical entry points. Files are cited by path from EXP notes: do not move or rename.
- [`docs/README.md`](docs/README.md): protocols, registrations/freezes, results and audits, with the title of each.
- Branches: `main` = old frozen state (pre-cleanup); `mission/*` = current line (this one: `mission/state-info-analyses`).
  Side lines, untouched: `posthoc-alphagenome`, `downstream-wip`, `wip/staged-cleanup-backup-2026-10-06`, and the worktree `../CpGRepresentationBenchmark-stage3`.
- Merging into `main` is Vincenzo's decision.
- Local only (git-ignored): `outputs/`, `logs/`, `data/` caches, `*.bak*`, `scripts/*queue_jobs*.txt*`.

## Datasets

`tcga_array` is the masking-reconstruction training/evaluation source.

| Dataset | Task | Config / protocol doc |
|---|---|---|
| `tcga_array` | masked reconstruction | `configs/datasets/tcga_array.yaml`, `docs/BENCHMARK_V2.md` |

## Masking scope: TCGA array, genome-wide

The masking benchmark's standard protocol is **genome-wide, seen-only** (no locus holdout):
every representation arm is evaluated against the full TCGA-array CpG universe on the same
persistent locus protocol. See `docs/BENCHMARK_DESIGN.md` for how the earlier chr1-restricted,
locus-holdout protocol (`unseen_locus`) relates to this one — it remains available as an
opt-in `heldout_fraction` for future strict-OOD representation work, but is no longer the default.

All arms share exactly:

- TCGA patient split;
- genome-wide CpG universe;
- persistent locus protocol (`data/protocols/tcga_array_genomewide_masking_seed17_noholdout.npz`);
- masking percentages;
- reconstruction architecture;
- optimizer/training budget;
- leakage-safe prior policy;
- metrics.

Only the CpG representation changes.

## Data layout

The repository now expects the data you transferred at these exact relative paths:

```text
data/
├── cpg/
│   └── registries/
│       ├── array_cpg_map.parquet
│       ├── epic_cpg_map.parquet
│       └── wgbs_cpg_map.parquet
├── derived/
│   └── ntv3_pre_chr1_atlas/
│       └── chr1_ntv3_pretrain_atlas_v1.h5
└── methylation/
    └── tcga_array_official_full.h5
```

The functional source data are **not duplicated**. `scripts/bootstrap_local_data.py` links them from the sibling `MehylPredictor` repository into:

```text
data/external/functional/locus_features_v1
data/external/functional/checkpoints/functional_encoder.pt
```

The functional chr1 embedding generated by this project is cached at:

```text
data/cache/representations/functional_annotations_chr1.h5
```

See `data/README.md` for the complete contract.

## Installation

```bash
conda activate cpg-repr-benchmark
python -m pip install -e ".[dev]"
pytest -q
```

## 1. Bootstrap and preflight

From the repository root:

```bash
python scripts/bootstrap_local_data.py
```

The script validates:

- `tcga_array_official_full.h5` (`beta`, `cpg_idx`, `sample_name`);
- alignment with `array_cpg_map.parquet`;
- the number of TCGA-array CpGs on chr1;
- the existing NTv3-pre atlas structure and embedding dimension;
- **complete NTv3 coverage of the dataset-defined chr1 CpG universe**;
- availability of the existing functional locus store and encoder checkpoint.

It also creates the functional symlinks and writes:

```text
data/local_manifest.json
```

If NTv3 does not cover every required chr1 CpG, preflight exits with code 2 rather than silently changing the benchmark universe.

## 2. Run the genome-wide masking benchmark

Each representation is registered in `configs/representations/future_models.yaml` and has a
matching genome-wide experiment config in `configs/experiments/masking/`. Run them in turn,
each against the same shared locus protocol (created by the first run, reused by the rest):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_masking_benchmark.py \
  --config configs/experiments/masking/functional_pca_genomewide.yaml --mode all
CUDA_VISIBLE_DEVICES=0 python scripts/run_masking_benchmark.py \
  --config configs/experiments/masking/cpgpt_small_genomewide.yaml --mode all
CUDA_VISIBLE_DEVICES=0 python scripts/run_masking_benchmark.py \
  --config configs/experiments/masking/cpgpt_large_genomewide.yaml --mode all
CUDA_VISIBLE_DEVICES=0 python scripts/run_masking_benchmark.py \
  --config configs/experiments/masking/deepcpg_genomewide.yaml --mode all
```

All four point to the same persistent locus protocol:

```text
data/protocols/tcga_array_genomewide_masking_seed17_noholdout.npz
```

so every arm is evaluated on the exact same genome-wide CpG universe. The actual resolved
representation keys are recorded per-run in `representation_manifest.json`.

## Masking benchmark

The standard protocol is **genome-wide, seen-only**: `experiment.locus_split.heldout_fraction: 0.0`,
so every candidate CpG is in the train-locus universe and only the `seen` view (masked targets
drawn from that train-locus universe) is evaluated. A nonzero `heldout_fraction` still produces
a genuine locus-disjoint split and an additional `unseen_locus` view (targets from a disjoint CpG
split never used as reconstruction-training context or target, with a leakage-safe prior fit from
**train patients × train loci only**) — this remains available for future strict-OOD work but is
not the default; see `docs/BENCHMARK_DESIGN.md`.

Default masking sweep:

```text
15%, 30%, 50%, 70%, 90%
```

## Outputs

Each run is written under:

```text
outputs/<task>/<dataset>/<representation>/<track>/seed_<seed>/<timestamp>-<config_hash>/
```

and contains at least:

```text
resolved_config.yaml
experiment.json
representation_manifest.json
patient_split.npz
locus_split.npz
prior_logit.npy
history.json
checkpoints/best.pt
checkpoints/last.pt
evaluation/seen/mask_*/metrics.json
evaluation/unseen_locus/mask_*/metrics.json  # only when heldout_fraction > 0
summary.json
```

Aggregate completed runs with:

```bash
python scripts/summarize_runs.py \
  --outputs outputs \
  --csv outputs/masking_summary.csv   # produced by scripts/summarize_runs.py when run; not currently present
```

## Representation-controlled comparison

The downstream reconstruction model is fixed:

```text
observed locus representation + observed methylation residual
        -> tokenization
        -> DeepSets patient encoder
        -> patient embedding

target locus representation + patient embedding
        -> residual decoder
        -> sigmoid(target prior + delta)
```

A learned adapter maps raw representations to a common latent width. Before the final paper comparison, we should additionally implement the fixed-dimensional train-locus PCA/IncrementalPCA control described in `docs/BENCHMARK_DESIGN.md`, so different raw embedding dimensions cannot create a parameter-count confound.

## Important interpretation of unseen loci

The current `unseen_locus` protocol guarantees that held-out CpGs are unseen by the **downstream reconstructor** and do not leak through the methylation prior.

A stronger claim that loci are unseen by the **representation encoder itself** requires auditing/retraining the functional encoder so its methylation-supervised fitting also respects the same locus split. Until that is verified, describe this arm as downstream-unseen rather than strict representation-OOD.

## Repository map

```text
configs/datasets/                  per-dataset h5/parquet paths and primary task definitions
configs/experiments/masking/       representation-controlled masking configs
configs/representations/           representation catalog and provenance
data/                              local data contract, caches and persistent protocols (not versioned)
docs/                              benchmark design, data contract, and per-dataset protocol docs
scripts/bootstrap_local_data.py    local data/symlink/coverage preflight
scripts/data/prepare_*.py          per-dataset raw -> methylation.h5/phenotypes.parquet preparation
scripts/data/build_master_cpg_registry.py
scripts/data/build_transfer_locus_protocols.py
scripts/data/build_common_locus_protocol.py
scripts/build_functional_pca_embedding.py
scripts/export_functional_feature_store.py
scripts/run_masking_benchmark.py
scripts/run_masking_benchmark_all.py
scripts/run_bio_validation.py
scripts/run_bio_validation_all.py
scripts/validate_feature_store.py
scripts/summarize_runs.py
src/cpg_repr_benchmark/            benchmark implementation
tests/                             synthetic invariants; no biological data required
```

CpGPT, MethylGPT, DNAmBERT, MethylProphet and genomic FMs should enter through canonical locus-only caches. Full native-model evaluations belong to a separate complete-method comparison and must not be mixed with the representation-controlled ranking.
