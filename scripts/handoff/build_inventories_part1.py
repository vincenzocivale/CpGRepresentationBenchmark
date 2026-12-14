"""model_inventory.csv and cohort_inventory.csv (T2 part 1). Facts only from store sidecars (.h5.json), configs/posthoc/*.yaml, patients.npz/split files on hal and data_bench counts.
Usage: python build_inventories_part1.py <scratch dir with sidecars.json, types.txt> <data_bench> <out_dir>"""
import sys, json, io
import pandas as pd
from pathlib import Path
SC, DB, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sc = json.loads(open(SC / "sidecars.json").read().splitlines()[0])
STORE = "/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark/data/cache/representations/"
# (arm, display, checkpoint label, family, sidecar key, store file, sha256 override, context_bp used in state_info_common.ARMS, notes)
M = [
 ("enformer_latent_native", "Enformer", "", "S2F", "enformer_latent_native", "enformer_latent_native.h5", None, 196608, ""),
 ("sei_latent_native", "Sei", "", "S2F", "sei_latent_native", "sei_latent_native.h5", None, 4096, ""),
 ("alphagenome_locus", "AlphaGenome", "", "S2F", "alphagenome_locus", "alphagenome_locus.h5", "3906d888964fe71e303e2437ae64445b3f91803dcc04d15484fc5d5565850e00", 1048576,
  "CONFLICT: sidecar window=524288 and docs/POSTHOC_ALPHAGENOME_REPORT.md (--window 524288 --margin 65536) vs state_info_common.ARMS 1048576 and build script default 2**20; sidecar sha256 not stored, value is from configs/posthoc/alphagenome_arm.yaml"),
 ("ntv3_post_latent_native", "NTv3", "post-2025", "S2F", "ntv3_post_latent_native", "ntv3_post_latent_native.h5", None, 65536, "species=human token 27 conditions the trunk"),
 ("ntv3_pre_latent_native", "NTv3", "pre-2025", "gLM", "ntv3_pre_latent_native", "ntv3_pre_latent_native.h5", None, 65536, ""),
 ("ntv3_v2_post", "NTv3", "post-2026", "S2F", "ntv3_v2_post_latent_1mb", "ntv3_v2_post_latent_1mb.h5", None, 1048576, "sidecar extraction_mode: no species conditioning of the trunk (human token reaches the head only)"),
 ("ntv3_v2_pre", "NTv3", "pre-2026", "gLM", "ntv3_v2_pre_latent_1mb", "ntv3_v2_pre_latent_1mb.h5", None, 1048576, "species none"),
 ("caduceus_ph_locus", "Caduceus-Ph", "", "gLM", "caduceus_ph_locus", "caduceus_ph_locus.h5", None, 131072, "mean of forward and reverse-complement pass"),
 ("cpgpt_large_locus", "CpGPT-large", "", "methylation FM", "cpgpt_locus_large", "cpgpt_locus_large.h5", "c08138cd83e08f5015521c2a5d42b88e1834f0670c84906590d9730223d7b71e", 2000,
  "sidecar has no sha256; value computed on hal 2026-12-14 (sha256sum) and equals the prefix c08138cd in docs/BIOLOGICAL_VALIDATION_V2_EXECUTION_AUDIT.md; sidecar says representation_mode=sequence (DNA-sequence encoder only), 512-d large model"),
 ("deepcpg_dna_locus", "DeepCpG-DNA", "", "methylation FM", "deepcpg_dna_locus", "deepcpg_dna_locus.h5", "e7280d5ff14d89a247e4cb3560a952250a3f1fa78daf653b9ec02761389b82b7", 1000,
  "sidecar dna_wlen=1001 (state_info_common.ARMS says 1000); sha256 computed on hal 2026-12-14, equals prefix e7280d5f in the execution audit"),
 ("regulatory_raw2492", "measured chromatin (ENCODE, 2,492 binary peak tracks)", "", "reference", "regulatory_histone_dnase__raw2492", "regulatory_histone_dnase__raw2492.h5", "1b8cd47bb0924e03c1434945c7a1b70904227a63775888b861b9918fae5142ff", None,
  "not a sequence model; sha256 from configs/posthoc/dimcontrol_arms.yaml; sidecar: feature_columns_sha256 e5922c35..."),
 ("regulatory_histone_dnase_v1", "histone + DNase SVD-256 (secondary)", "", "reference", "regulatory_histone_dnase__global_svd256__discovery_chr1_19", "regulatory_histone_dnase__global_svd256__discovery_chr1_19.h5", "fa3a816338ce", None,
  "sha256 prefix only (docs/EWAS_V2_RESULTS.md); compressor fitted on chr1-19 loci"),
]
rows = []
for arm, disp, ck, fam, key, f, sha, ctx, note in M:
    s = sc[key]
    rows.append(dict(arm_id=arm, display_name=disp, checkpoint_label=ck, family=fam,
        source_checkpoint=s.get("checkpoint") or s.get("source", ""), checkpoint_revision=s.get("checkpoint_revision", ""),
        native_dim=s.get("native_dim") or s.get("embedding_dim") or (s["shape"][1] if "shape" in s else ""),
        context_bp_sidecar=s.get("context_length", s.get("window", "")), context_bp_state_info_common=ctx if ctx else "", read_region_bp=s.get("read_region_bp", ""),
        resolution_bp=s.get("resolution_bp", s.get("bin_resolution_bp", "")), pooling_or_extraction=s.get("extraction_mode", s.get("definition", s.get("kind", ""))),
        dtype=s.get("dtype", ""), supervision=s.get("supervision", ""), species_conditioning=s.get("species", ""), n_loci=s.get("n_loci", 408399),
        sha256=s.get("sha256", sha or ""), store_path=STORE + f, sidecar_path=STORE + f + ".json", torch_version=s.get("torch_version", ""),
        transformers_version=s.get("transformers_version", ""), created_utc=s.get("created_utc", ""), notes=note))
pd.DataFrame(rows).to_csv(OUT / "model_inventory.csv", index=False); print("model_inventory", len(rows))

C = []
def add(cohort, split, group, n, ncpg="", src="", note=""):
    C.append(dict(cohort=cohort, split=split, group=group, n_samples=n, n_cpgs=ncpg, source_file=src, notes=note))
T = pd.read_csv(io.StringIO("\n".join(l for l in (SC / "types.txt").read_text().splitlines() if l.startswith(("project_gdc", "TCGA", "TARGET")))))
S = "hal outputs/encode_atlas_v1/patients.npz + sample_metadata_gdc.csv (project_gdc)"
for sp in ("train", "validation", "test"):
    t = T[sp].sum(); tc = T[T.project_gdc.str.startswith("TCGA")][sp].sum(); tg = T[T.project_gdc.str.startswith("TARGET")][sp].sum()
    add("TCGA+TARGET array (tcga_array_official_full.h5)", sp, "all", int(t), 408399, S, "9,178 samples after canonical rebuild (9,194 raw measurements, 16 not kept, reason not traced); sample type (tumour/normal) NOT recorded: IDs are patient level")
    add("TCGA+TARGET array (tcga_array_official_full.h5)", sp, "TCGA", int(tc), 408399, S)
    add("TCGA+TARGET array (tcga_array_official_full.h5)", sp, "TARGET", int(tg), 408399, S)
for r in T.itertuples():
    for sp in ("train", "validation", "test"):
        add("TCGA+TARGET array (tcga_array_official_full.h5)", sp, r.project_gdc, int(getattr(r, sp)), 408399, S)
add("CpG universe", "all", "array CpG sites in the TCGA matrix", 408399, 408399, "hal data/methylation/tcga_array_official_full.h5 (cpg_idx)", "autosomes only")
add("CpG universe", "all", "sites with train observations >= 3,671 (50% of 7,342)", 405839, 405839, "hal outputs/mean_beta_decodability_v1/target_train_mean_beta.npz (count, mean) ; mean_beta_decodability.min_count", "2,560 sites below the rule")
add("CpG universe", "all", "probe set: also finite replication timing (R25 and all state-info probes)", 405786, 405786, "hal data/derived/bioval_v2/replication_domains/cpg_rt_universe.parquet joined; state_info_common.universe valid", "53 sites without RT; counted on hal 2026-12-14")
add("CpG universe", "train chromosomes", "chr1-19 (held-out-chromosome protocol, representation reader)", 388599, 388599, "docs/r55_runbook.md (unseen train_loci=388599) and sidecar regulatory n_fit_loci", "chr20-22 = 19,800 sites (docs/UNSEEN_LOCUS_CHR20_22.md); 408,399-388,599=19,800")
add("CPTAC-3 EPIC (R45/R56)", "evaluation", "all retained", 1339, 429633, "data_bench/out_of_array/counts.json", "1,445 samples total, 106 excluded (>30% missing); 380,817 shared benchmark loci + 48,816 EPIC-only target loci (>=90% non-missing); matrix 1339 x 429,633")
add("CPTAC-3 EPIC (R45/R56)", "evaluation", "evaluation samples (668 or 670: 670 used for network, 669 fix the oracle prior per FIGURE_DATA.md)", 670, 48816, "data_bench/out_of_array/analysis_meta.json (n_eval_samples 670, n_targets 48816)", "tissue counts (retained 1,339): lung 306, kidney 251, uterus 225, brain 185, skin 158, pancreas 108, other head-neck sites 106; evaluation 670 vs retained 1,339: how the 669 non-evaluation samples are used (prior fit) not re-derived here")
add("GSE90496 (CNS tumours, Capper 2018)", "train", "all", 2241, 485447, "hal outputs/external_gse90496_v1/protocol/split.csv", "split stratified on 91 methylation classes, seed 20260925")
add("GSE90496 (CNS tumours, Capper 2018)", "validation", "all", 280, 485447, "hal outputs/external_gse90496_v1/protocol/split.csv")
add("GSE90496 (CNS tumours, Capper 2018)", "test", "all", 280, 485447, "hal outputs/external_gse90496_v1/protocol/split.csv + data_bench/gse90496/summary.csv n_samples=280", "FFPE 1,878 / frozen 923 over all 2,801; nan_fraction_final 0.1168 (data/processed/GSE90496/qc.json)")
add("GSE55763 (blood, age)", "train", "all", 2132, 485447, "hal outputs/external_gse55763_v1/protocol/split_manifest.json", "2,664 samples after QC; not verified whether used in the paper")
add("GSE55763 (blood, age)", "validation", "all", 266, 485447, "same")
add("GSE55763 (blood, age)", "test", "all", 266, 485447, "same")
pd.DataFrame(C).to_csv(OUT / "cohort_inventory.csv", index=False); print("cohort_inventory", len(C))
