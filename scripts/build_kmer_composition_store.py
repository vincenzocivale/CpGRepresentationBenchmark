"""R47 k-mer baseline store: R31 composition features (k=1..5 in 2 kb + GC/CpG o/e at 200 bp, 1 kb, 5 kb; 1370-d) as a reader store.

Rows follow cpg_idx ascending (the R31 universe order); features are z-scored per column over all 408,399 loci (no labels
involved; the TCGA masking configs hold out no loci), float32. The reader applies LayerNorm on the input row, as for every arm.
"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import h5py, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "outputs/paper_state_info_v1/r31/composition_k5_n408399.npy"
out = ROOT / "data/cache/representations/kmer_composition.h5"
C = np.load(src)
L = pd.read_parquet(ROOT / "outputs/encode_atlas_v1/loci.parquet", columns=["cpg_idx", "chr", "pos"]).sort_values("cpg_idx").reset_index(drop=True)
assert len(L) == C.shape[0] == 408399 and np.isfinite(C).all()
mu, sd = C.mean(0, dtype=np.float64), C.std(0, dtype=np.float64)
assert (sd > 0).all()
Z = ((C - mu) / sd).astype(np.float32)
tmp = out.with_suffix(".h5.tmp")
with h5py.File(tmp, "w") as h:
    h.create_dataset("cpg_idx", data=L.cpg_idx.to_numpy(np.int64))
    h.create_dataset("chromosome", data=L.chr.to_numpy().astype("S8"))
    h.create_dataset("coordinate", data=L.pos.to_numpy(np.int64))
    h.create_dataset("embedding", data=Z, chunks=(1024, Z.shape[1]))
tmp.rename(out)
sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
meta = dict(n_loci=len(L), genome_build="GRCh38", representation="kmer_composition", native_dim=Z.shape[1], dtype="float32", patient_specific=False,
            locus_fit_scope="none_sequence_statistics", supervision="none", source_features=str(src.relative_to(ROOT)),
            features="k-mer frequencies k=1..5 in a 2 kb window (4+16+64+256+1024) + GC and CpG o/e at 200 bp, 1 kb, 5 kb (6)",
            standardisation="per-column z-score over all 408,399 loci", sha256=sha, created_utc=datetime.now(timezone.utc).isoformat())
out.with_suffix(".h5.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: meta[k] for k in ("n_loci", "native_dim", "sha256")}))
