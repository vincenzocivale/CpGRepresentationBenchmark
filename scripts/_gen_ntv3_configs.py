"""One-off generator for the ntv3 post/pre masking configs + representation catalog (sha filled by --fill-sha after extraction)."""
import copy, json, sys
from pathlib import Path
import yaml

BASE = yaml.safe_load(Path("configs/experiments/posthoc_alphagenome/tcga/alphagenome_locus__seed17.yaml").read_text())
ARMS = {  # key: (repr name, short, dim, sup, source)
    "latent": ("ntv3_post_latent_native", "ntv3post_latent", 1536, "supervised on experimental functional-genomics tracks (not methylation-specific); reference-sequence-only input, species=human",
               "NTv3_650M_post (hg38 human) final deconv-tower embedding (1536-d, pre-head) at the CpG cytosine, 1 bp, 65,536 bp window"),
    "functional": ("ntv3_post_functional_native", "ntv3post_functional", 7362, "supervised on experimental functional-genomics tracks (not methylation-specific); reference-sequence-only input, species=human",
                   "NTv3_650M_post all 7,362 human bigWig track outputs (raw softplus) at the CpG cytosine, 1 bp"),
    "prelatent": ("ntv3_pre_latent_native", "ntv3pre_latent", 1536, "self-supervised sequence-only pre-training (no functional-track supervision); within-family contrast to ntv3_post",
                  "NTv3_650M_pre final deconv-tower embedding (1536-d) at the CpG cytosine, 1 bp, 65,536 bp window"),
}
sha = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 and sys.argv[1] == "--fill-sha" else {}
cat = {}
for key, (name, short, dim, sup, src) in ARMS.items():
    rep = {"name": name, "family": "genomic_fm", "track": "native_frozen", "component": "locus_only", "mode": "precomputed",
           "store_h5": f"data/cache/representations/{name}.h5", "source": src,
           "provenance": {"genome_build": "GRCh38", "patient_specific": False, "reference_genome_only": True, "supervision": sup,
                          "locus_fit_scope": "external_pretrained", "dim": dim, "context_length": 65536, "resolution_bp": 1,
                          "pooling": "single base of the cytosine (no pooling)", "orientation": "forward only", "compression": "none (raw)",
                          "license": "InstaDeep Open Model Licence v1.0 (non-commercial)", "primary": key == "latent",
                          "sha256": sha.get(name, "FILL_AFTER_EXTRACTION")}}
    cat[name] = rep
    for seed in (17, 42, 97):
        c = copy.deepcopy(BASE)
        c["experiment"]["name"] = f"{short}_s{seed}_m50"
        c["experiment"]["output_root"] = "outputs/ntv3_posthoc/benchmark"
        c["representation"] = {k: v for k, v in rep.items() if k != "name"} | {"name": name}
        c["representation"]["provenance"] = {"patient_specific": False, "supervision": sup, "role": "posthoc", "locus_fit_scope": "external_pretrained",
                                              "dim": dim, "sha256": rep["provenance"]["sha256"]}
        c["training"]["seed"] = seed
        c["training"]["mask_fractions"] = [0.15, 0.3, 0.5, 0.7, 0.9]
        c["evaluation"]["mask_fractions"] = [0.15, 0.3, 0.5, 0.7, 0.9]
        # the HDF5 store is read fully into RAM once (float32); keep workers at 0 for the 7,362-d store so it is never replicated
        c["training"]["num_workers"] = 0 if key == "functional" else 8
        p = Path(f"configs/experiments/masking/ntv3_{ {'latent':'post_latent','functional':'post_functional','prelatent':'pre_latent'}[key] }__seed{seed}.yaml")
        p.write_text(yaml.safe_dump(c, sort_keys=True))
Path("configs/representations/ntv3_post.yaml").write_text(yaml.safe_dump({"representations": cat}, sort_keys=False))
