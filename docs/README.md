# docs/ index

Every protocol, registration, freeze and report of the benchmark. Titles are the first heading of each file, verbatim
(some are in Italian). Files are cited by path from EXP notes and the manuscript: do not rename or move them.
Also here: `figures/` (EWAS-v3 main AUROC figure) and `LOYFER_PRIMARY_FAILURE_AUDIT_sources.json` (sources of the Loyfer audit).

## Design and data contracts

- [`ADDING_REPRESENTATIONS.md`](ADDING_REPRESENTATIONS.md): Adding a CpG representation
- [`BENCHMARK_DESIGN.md`](BENCHMARK_DESIGN.md): Benchmark design
- [`BENCHMARK_V2.md`](BENCHMARK_V2.md): Benchmark V2: representation-first experimental design
- [`COORDINATE_NATIVE_DATA.md`](COORDINATE_NATIVE_DATA.md): Coordinate-native CpG data contract
- [`DATA_CONTRACT.md`](DATA_CONTRACT.md): Data contract
- [`OUTPUT_SCHEMA.md`](OUTPUT_SCHEMA.md): Output schema
- [`REGULATORY_REPRESENTATION.md`](REGULATORY_REPRESENTATION.md): Regulatory representation: design contract and candidate arms
- [`REGULATORY_CONFIRMATION_FAIRNESS.md`](REGULATORY_CONFIRMATION_FAIRNESS.md): Confirmation matrix: fairness contract
- [`SEI_REPRESENTATION.md`](SEI_REPRESENTATION.md): Sei locus representations
- [`GENOMIC_CONTEXT_DECODABILITY.md`](GENOMIC_CONTEXT_DECODABILITY.md): Genomic-context decodability (`genomic_context_decodability_v1`)
- [`EWAS_CATALOG_EXPANSION.md`](EWAS_CATALOG_EXPANSION.md): EWAS Catalog expansion: stato e regole
- [`EXTERNAL_RECONSTRUCTION_RUNNER.md`](EXTERNAL_RECONSTRUCTION_RUNNER.md): External reconstruction confirmation: runner, gate, checkpoint policy, Experiment B (implementation)

## Protocols (written before the runs)

- [`B4_TRAINING_OBJECTIVE_ABLATION_PROTOCOL.md`](B4_TRAINING_OBJECTIVE_ABLATION_PROTOCOL.md): B4 - Controlled ablation of the training objective (pre-registration)
- [`B8_DOWNSTREAM_PROTOCOL.md`](B8_DOWNSTREAM_PROTOCOL.md): B8 downstream-utility analysis: PROTOCOL (pre-registered before any run)
- [`BIOLOGICAL_VALIDATION_V2.md`](BIOLOGICAL_VALIDATION_V2.md): Biological validation v2: protocollo ratificato (pre-registrazione)
- [`EXTERNAL_GSE90496_PROTOCOL.md`](EXTERNAL_GSE90496_PROTOCOL.md): Coorte esterna GSE90496: protocollo pre-specificato (scritto il 23/10/2026, prima di qualsiasi addestramento o risultato)
- [`EXTERNAL_RECONSTRUCTION_PROTOCOL.md`](EXTERNAL_RECONSTRUCTION_PROTOCOL.md): External reconstruction confirmation on GSE40279: PROTOCOL (v1.2: AMENDMENT 2, pre-B / pre-test, decided AFTER the Experiment-A validation results were seen)
- [`REGULATORY_CONFIRMATION_PROTOCOL.md`](REGULATORY_CONFIRMATION_PROTOCOL.md): Regulatory confirmation protocol (frozen before any run)
- [`UNSEEN_LOCUS_CHR20_22.md`](UNSEEN_LOCUS_CHR20_22.md): Strict unseen-locus (chromosome) transfer: chr20 / chr21 / chr22

## Registrations and freezes

- [`BIOLOGICAL_VALIDATION_V2_LAUNCH_REGISTRATION.md`](BIOLOGICAL_VALIDATION_V2_LAUNCH_REGISTRATION.md): biological_validation_v2: launch registration (phase 2a)
- [`BIOLOGICAL_VALIDATION_V2_SENSITIVITY_AND_EXPLORATORY_REGISTRATION.md`](BIOLOGICAL_VALIDATION_V2_SENSITIVITY_AND_EXPLORATORY_REGISTRATION.md): biological_validation_v2: registration of the frozen sensitivities (Part A) and of the EXPLORATORY POST-HOC Loyfer analyses (Part B)
- [`CONFIRMATORY_FREEZE_DRAFT.md`](CONFIRMATORY_FREEZE_DRAFT.md): BOZZA - Freeze confermativo per il test one-shot (NON approvato, NON eseguito)
- [`CONFIRMATORY_FREEZE_V2.md`](CONFIRMATORY_FREEZE_V2.md): Freeze confermativo v2 (BOZZA) - valutazione one-shot sul TEST TCGA del pannello post-hoc
- [`EWAS_V2_REGISTRATION.md`](EWAS_V2_REGISTRATION.md): EWAS-v2 registration (protocol v1)
- [`EWAS_V3_EXECUTION.md`](EWAS_V3_EXECUTION.md): Approved EWAS-v3 execution
- [`EWAS_V3_MAIN_PANEL.md`](EWAS_V3_MAIN_PANEL.md): EWAS-v3: main-paper panel freeze
- [`EXP5_CANDIDATE_COMPLETION_REGISTRATION.md`](EXP5_CANDIDATE_COMPLETION_REGISTRATION.md): exp5_candidate_completion: registration (written 2026-10-05, before any candidate result exists)
- [`LOYFER_PRIMARY_FAILURE_AUDIT_REGISTRATION.md`](LOYFER_PRIMARY_FAILURE_AUDIT_REGISTRATION.md): Loyfer primary failure audit: REGISTRATION (EXPLORATORY POST-HOC)
- [`REGULATORY_DISEASE_CONTEXT_REVIEW_V1.md`](REGULATORY_DISEASE_CONTEXT_REVIEW_V1.md): Frozen disease-context review
- [`REGULATORY_MECHANISTIC_ATTRIBUTION_V1.md`](REGULATORY_MECHANISTIC_ATTRIBUTION_V1.md): Exploratory post-hoc regulatory mechanism campaign

## Results and reports

- [`BIOLOGICAL_VALIDATION_V2_RESULTS.md`](BIOLOGICAL_VALIDATION_V2_RESULTS.md): biological_validation_v2: RESULTS (report only)
- [`BIOLOGICAL_VALIDATION_V2_SENSITIVITY_AND_EXPLORATORY_RESULTS.md`](BIOLOGICAL_VALIDATION_V2_SENSITIVITY_AND_EXPLORATORY_RESULTS.md): biological_validation_v2: SENSITIVITY and EXPLORATORY POST-HOC RESULTS (report only)
- [`BIOLOGICAL_VALIDATION_V2_FINAL_REPORT.md`](BIOLOGICAL_VALIDATION_V2_FINAL_REPORT.md): biological_validation_v2: FINAL REPORT (formal closure)
- [`EWAS_V2_RESULTS.md`](EWAS_V2_RESULTS.md): EWAS-v2 results (frozen protocol v1)
- [`EWAS_V3_RESULTS.md`](EWAS_V3_RESULTS.md): EWAS-v3: approved panel results
- [`EXP5_CANDIDATE_COMPLETION_RESULTS.md`](EXP5_CANDIDATE_COMPLETION_RESULTS.md): exp5_candidate_completion results (discovery-campaign completion)
- [`EXTERNAL_RECONSTRUCTION_FINAL_REPORT.md`](EXTERNAL_RECONSTRUCTION_FINAL_REPORT.md): External reconstruction confirmation (GSE40279): final report
- [`LOYFER_PRIMARY_FAILURE_AUDIT.md`](LOYFER_PRIMARY_FAILURE_AUDIT.md): Loyfer primary failure audit: REPORT (EXPLORATORY POST-HOC)
- [`POSTHOC_ALPHAGENOME_REPORT.md`](POSTHOC_ALPHAGENOME_REPORT.md): AlphaGenome as a post-hoc comparator, and a compression diagnostic for the regulatory arm
- [`REGULATORY_CONFIRMATION_RESULTS.md`](REGULATORY_CONFIRMATION_RESULTS.md): Regulatory confirmation: results

## Audits

- [`BIOLOGICAL_VALIDATION_V2_EXECUTION_AUDIT.md`](BIOLOGICAL_VALIDATION_V2_EXECUTION_AUDIT.md): biological_validation_v2: pre-execution audit (phase 1)
- [`BIOLOGICAL_VALIDATION_V2_EXPLORATORY_POSTHOC_PROVENANCE_AUDIT.md`](BIOLOGICAL_VALIDATION_V2_EXPLORATORY_POSTHOC_PROVENANCE_AUDIT.md): EXPLORATORY POST-HOC: B4 pretraining / provenance audit of the sequence comparators (documentation only, no computation)
- [`REPRESENTATION_PROVENANCE.md`](REPRESENTATION_PROVENANCE.md): Representation provenance audit

## Data-preparation reports (`bioval_v2_prep/`)

- [`3d_genome_PREP.md`](bioval_v2_prep/3d_genome_PREP.md): 3d_genome axis: preparation report (bioval_v2)
- [`external_methylation_programs_PREP.md`](bioval_v2_prep/external_methylation_programs_PREP.md): external_methylation_programs: Loyfer 2023 WGBS atlas preparation (facts only)
- [`regulatory_activity_PREP.md`](bioval_v2_prep/regulatory_activity_PREP.md): regulatory_activity (FANTOM5 enhancer activity) - data prep report
- [`replication_domains_PREP.md`](bioval_v2_prep/replication_domains_PREP.md): replication_domains PREP (facts only)
