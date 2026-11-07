#!/usr/bin/env python3
"""Attach complete per-artifact provenance without changing any analysis values."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cpg_repr_benchmark.regulatory_mechanistic_attribution import Campaign,write_json,sha

c=Campaign(ROOT)
for stage,names in [
    ('profiles',['cpg_regulatory_context_profiles.parquet','cpg_mark_tissue_occurrence.parquet']),
    ('stop2_occurrence_enrichment',['ewas_regulatory_enrichment.parquet']),
    ('stop3_exact_attribution',['ewas_oof_backprojected_attribution.parquet','ewas_group_attribution_summary.parquet','backprojection_identity.json']),
    ('stop4_concordance',['ewas_enrichment_attribution_concordance.parquet','ewas_task_interpretation_audit.parquet']),
    ('reconstruction_association',['reconstruction_regulatory_breadth_association.parquet','reconstruction_breadth_deciles.parquet']),
]:
    c.verify_stage(stage,names)
artifacts=[p for p in c.out.iterdir() if p.is_file() and not p.name.endswith('.manifest.json')]
for path in sorted(artifacts):
    write_json(c.out/(path.name+'.manifest.json'),dict(c.provenance,artifact=path.name,artifact_sha256=sha(path),
        provenance_scope='Dedicated exploratory post-hoc campaign; all primary inputs/results unchanged',
        finalization_script_hash=sha(Path(__file__))))
tests=json.loads((c.out/'test_results.json').read_text())
if tests['status']!='passed' or tests['tests_source_hash']!=sha(ROOT/'tests/test_regulatory_mechanistic_attribution.py'):
    raise ValueError('Recorded tests missing or stale')
c.manifest('complete',{'n_artifacts':len(artifacts),'tests':tests,
    'gpu_jobs_launched':False,'finalization_script_hash':sha(Path(__file__))})
print('Finalized',len(artifacts),'artifacts with individual provenance manifests')
