# Strict unseen-locus (chromosome) transfer: chr20 / chr21 / chr22

Question: does a locus representation support reconstruction of CpGs on chromosomes the decoder never saw as a target, prior, or
context? Everything except the held-out chromosome set is identical to the TCGA genome-wide masking benchmark.

## Design

* New opt-in config key `experiment.locus_split.heldout_chromosomes: [chr20, chr21, chr22]` (requires `dataset.cpg_registry`;
  `heldout_fraction` must be 0). Without the key nothing changes: legacy protocols/configs follow the exact same code path and the
  protocol `.npz` keeps its legacy keys (regression-tested). Code: `chromosome_locus_split`, `assert_no_heldout_chromosomes`,
  `load_or_create_locus_protocol(..., heldout_chromosomes, chromosome_labels)` in `src/cpg_repr_benchmark/data/splits.py`;
  `chromosome_by_cpg` in `data/chromosomes.py`; wiring + hard asserts in `scripts/run_masking_benchmark.py`.
* Protocol file: `outputs/unseen_chr20_22/loci_protocol_chr20_22.npz` (new; `data/protocols/*.npz` and
  `outputs/encode_atlas_v1/*` are never written). It also stores the chromosome list; reuse with a different list fails.
  Universe: the 408,399 array CpGs of the TCGA matrix (19,800 on chr20-22 held out, rest train); a representation that does not
  cover all of them fails explicitly (no per-arm intersection).
* Patients: unchanged frozen protocol `outputs/encode_atlas_v1/patients.npz` (train 7342 / val 918 / test 918). Evaluation uses
  `patient_view: validation` + `require_patient_view: validation`; TEST is never read.
* Views: `seen` (train loci, validation patients) and `unseen_locus` (context = train loci observed in the validation patient;
  targets = chr20-22 loci), mask fractions 0.15/0.3/0.5/0.7/0.9, model selection at 0.5 on train loci only (the
  validation set used for checkpoint selection has targets from train loci, never chr20-22).
* Decoder/optimizer/budget: copied from the existing seeded configs (120 epochs, bs 8, lr 1e-4, panel 2048). cpgpt_large and
  alphagenome have no seeded 120-epoch config, so they take the raw2492 seeded config with only the representation block
  swapped (their genome-wide configs used 30 epochs; here all arms share one budget). Generator: `scripts/make_unseen_chr20_22_configs.py`.

## Guarantees (what is excluded and how it is enforced)

| Component | chr20-22 excluded? | Mechanism |
|---|---|---|
| Prior (per-locus mean) | yes | `compute_leakage_safe_priors` reads only train patients x `train_columns` (HDF5 never reads other columns); heldout loci get the single global train-block mean |
| Decoder training targets and contexts | yes | train/val `MaskingDataset` use `train_columns` for context and target |
| Scaler / input statistics | n/a | the model has no input scaler; the representation is consumed as stored (raw native embeddings, no PCA/SVD in this project) |
| Fitted components (learned adapter Linear raw_dim -> 256, decoder) | yes | trained only on train-locus examples; chr20-22 embedding rows are only looked up at evaluation |
| Representation fitting | none | all arms are frozen native embeddings; nothing is fitted on loci |

Runtime asserts (when the option is on): no held-out chromosome in `train_columns` nor in the prior-fit loci
(`assert_no_heldout_chromosomes`), train/heldout disjoint, heldout non-empty. The saved `locus_split.npz` of each run lets you
re-audit. Tests: `tests/test_chromosome_holdout.py` (exact split, protocol reuse/mismatch, legacy format regression, config checks,
synthetic end-to-end run with check that train loci contain no held-out chromosome and held-out priors are the single global value).

## Limits (must be declared)

* External pre-trained models (CpGPT, NTv3 pre/post, Enformer, AlphaGenome) may have seen chr20-22 sequence and/or functional
  tracks during their own pre-training (Enformer/Sei-style models use chromosome-split training sets, but those splits are not the
  one used here; NTv3/AlphaGenome/CpGPT: not guaranteed). The experiment tests transfer of the *downstream methylation decoder* to
  unseen loci, not independence of the encoder from those chromosomes. ENCODE tracks (regulatory_raw2492) are measured data, not a model.
* The patient-side signal still includes methylation of the same validation patient at train loci (context); no patient values at
  chr20-22 are visible to the model (targets are masked, and chr20-22 are never context).
* Chromosome-level hold-out is only one OOD axis; neighbouring-locus correlation is removed across chromosomes.

## Commands

```bash
# regenerate configs (idempotent)
PYTHONPATH=$PWD/src .venv-cpgpt/bin/python scripts/make_unseen_chr20_22_configs.py
# tests (CPU)
PYTHONPATH=$PWD/src nice -n 10 .venv-cpgpt/bin/python -m pytest -q tests/test_chromosome_holdout.py
# one run (GPU; one process at a time) - full list in scripts/run_unseen_chr20_22_queue_entries.txt
PYTHONPATH=$PWD/src flock /data2/home/vcivale/.gpu_extract.lock nice -n 5 python scripts/run_masking_benchmark.py \
  --config configs/experiments/unseen_chr20_22/regulatory_raw2492__seed17.yaml --mode all
```

Outputs: `outputs/unseen_chr20_22/benchmark/masking/tcga_array_genomewide/<representation>/native_frozen/seed_<s>/<ts>-<hash>/evaluation/validation/{seen,unseen_locus}/mask_<f>/`.
Priority order: raw2492, ntv3_post_latent, ntv3_pre_latent, enformer_latent, cpgpt_large_locus, (optional) alphagenome_locus; seeds 17/42/97.
Expected cost: ~5 h per run (raw2492 seed 17 took ~5 h for 120 epochs), 15 runs ~ 75 h.
