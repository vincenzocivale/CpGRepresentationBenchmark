import yaml, json, sys
from pathlib import Path
base = yaml.safe_load(Path('configs/experiments/posthoc_alphagenome/tcga/alphagenome_locus__seed17.yaml').read_text())
arms = {'latent': ('sei_latent_native', 15360, 'latent_native', 'Sei pre-classifier tensor (spline_tr 960x16, forward), non-canonical'),
        'func': ('sei_functional_native', 21907, 'functional_native', 'Sei 21,907 predicted chromatin profiles, mean(fwd,RC), no compression'),
}
reps = {}
for key, (name, dim, mode, desc) in arms.items():
    path = f'data/cache/representations/{name}.h5'
    side = json.loads(Path(path + '.json').read_text())
    prov = dict(patient_specific=False, supervision='supervised on experimental chromatin profiles (not methylation-specific); reference-sequence-only input at inference',
                role='primary' if key == 'latent' else 'secondary', locus_fit_scope='external_pretrained',
                dim=dim, sha256=side['sha256'])
    reps[name] = dict(name=name, family='genomic_fm', track='native_frozen', component='locus_only', mode='precomputed', store_h5=path,
                      source=f'{desc}; GRCh38 4096-bp window centred on the CpG cytosine; scripts/build_sei_embedding.py; docs/SEI_REPRESENTATION.md',
                      provenance=prov)
    for seed in (17, 42, 97):
        c = yaml.safe_load(yaml.dump(base))
        run = f'sei_{key}_s{seed}_m50'
        c['experiment']['name'] = run
        c['experiment']['output_root'] = 'outputs/sei_phase1/benchmark'
        c['representation'] = {k: v for k, v in reps[name].items()}
        c['training']['seed'] = seed
        c['training']['mask_fractions'] = [0.15, 0.3, 0.5, 0.7, 0.9]
        c['evaluation']['mask_fractions'] = [0.15, 0.3, 0.5, 0.7, 0.9]
        Path(f'configs/experiments/masking/sei_{key}_s{seed}_m50.yaml').write_text(
            f'# Sei Phase 1 ({name}), seed {seed}, mask 0.50 only; cloned from posthoc_alphagenome/tcga/alphagenome_locus__seed17.yaml\n' + yaml.safe_dump(c, sort_keys=False))
Path('configs/representations/sei.yaml').write_text('# Sei (official pretrained, reference-sequence-only). Primary = sei_latent_native (outputs/representation_audit/sei_primary_choice.json)\nrepresentations:\n' + yaml.safe_dump(reps, sort_keys=False))
