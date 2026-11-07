# Sei locus representations

Model: official pretrained human Sei, FunctionLab/sei-framework (commit 1e16bff), weights `model/sei.pth` from
Zenodo 10.5281/zenodo.4906997 `sei_model.tar.gz` (CC-BY-4.0; md5 4297aafb711aec4ecccb645b8928ea26, sei.pth
sha256 9d4771d5363e4955eec2a36567fedac986191f64c7874c85bfb9e203c7f60783, architecture file sei.py sha256
3871abd56110b601e30d2d50c26aec2e7475ace3e9764a4740abbb0431a5d012). Extracted to `data/external/sei/` (not tracked).
Official architecture is loaded from the tarball's `sei.py`; no selene install needed.

Input: 4096 bp of GRCh38 reference (`GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta`), one-hot ACGT (N = 0.25 on all
channels, as selene). Window = `fasta[pos-1-2048 : pos-1+2048]` for the registry's 1-based cytosine `pos`: the C is index
2048 (2048 bp left, 2047 right; a 4096-bp window has no exact central base). 'N' pads beyond chromosome ends
(0 of 408,399 loci are affected). Registry check: all 408,399 loci are `C` at `pos` followed by `G` (forward strand).

Output of Sei: 21,907 sigmoid chromatin profiles (TF, histone, DNase; `target.names`) -> 40 sequence classes (not used).
Official inference averages forward and reverse-complement predictions (`non_strand_specific: mean`).

| store | definition | dim |
|---|---|---|
| `sei_latent_native.h5` | `spline_tr` output (960 ch x 16 B-spline bins), flattened channel-major; the tensor entering the classifier; forward strand only; non-canonical | 15,360 |
| `sei_functional_native.h5` | sigmoid probabilities of all 21,907 tracks, mean(fwd, RC) as official; no transform (float16) | 21,907 |

Primary arm (policy-updated; first decided before any benchmarking, `outputs/representation_audit/sei_primary_choice.json`):
`sei_latent_native` (raw; no SVD/PCA anywhere per policy; the svd256 subcommand exists but is unused). It is a non-canonical activation, documented as such.
Build: `scripts/build_sei_embedding.py extract|svd256`; code `src/cpg_repr_benchmark/representations/sei.py`;
tests `tests/test_sei_representation.py`. Note: `HDF5RepresentationStore` loads the full matrix as float32 in RAM
(~36 GB for functional_native, ~25 GB for latent_native over 408,399 loci).
