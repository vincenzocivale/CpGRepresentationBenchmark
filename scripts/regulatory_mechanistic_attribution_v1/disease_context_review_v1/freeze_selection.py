from resource_limits import limit_cpu
limit_cpu()
import hashlib,json,subprocess
from pathlib import Path
import pandas as pd,yaml
root=Path(__file__).resolve().parents[3];out=root/'outputs/regulatory_mechanistic_attribution_v1/disease_context_review_v1';out.mkdir(exist_ok=True)
protocol=root/'configs/regulatory_mechanistic_attribution_v1/disease_context_review_v1/protocol.yaml'
source=root/'outputs/regulatory_mechanistic_attribution_v1/ewas_enrichment_attribution_concordance.parquet'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
flags=dict(analysis_status='exploratory_posthoc',can_change_primary_claim=False,can_change_representation=False,can_change_ewas_panel=False)
manifest=json.loads((source.parent/(source.name+'.manifest.json')).read_text());assert sha(source)==manifest['artifact_sha256']
for name,p in [('protocol_frozen.yaml',protocol)]:
 dest=out/name
 if dest.exists() and dest.read_bytes()!=p.read_bytes():raise ValueError('Review protocol changed')
 if not dest.exists():dest.write_bytes(p.read_bytes())
panel=yaml.safe_load((root/'configs/ewas_v3/main_trait_panel.yaml').read_text())
x=pd.read_parquet(source)
rows=[];audit=[]
for task in panel['main_tasks']:
 s=x[(x.task==task['task'])&(x.feature_level=='mark_tissue')&(x.classification=='enriched_and_used')].copy()
 s['ranking_absolute_contribution']=s.mean_signed_contribution_difference.abs()
 s=s.sort_values(['ranking_absolute_contribution','mark','tissue_group'],ascending=[False,True,True],kind='stable').head(3)
 for rank,(_,r) in enumerate(s.iterrows(),1):
  d=r.to_dict();d.update(rank=rank,trait=task['trait'],source_EWAS_PMID=str(task['PMID']).removesuffix('.0'),source_analysis_id=task['source_analysis_id'],source_EWAS_sample_tissue=task['tissue'],**flags)
  rows.append(d)
 audit.append(dict(task=task['task'],trait=task['trait'],source_EWAS_PMID=str(task['PMID']).removesuffix('.0'),source_EWAS_sample_tissue=task['tissue'],n_selected=len(s),**flags))
s=pd.DataFrame(rows);a=pd.DataFrame(audit)
for name,frame in [('selected_top3_frozen.tsv',s),('task_selection_audit.tsv',a)]:
 content=frame.to_csv(sep='\t',index=False).encode();p=out/name
 if p.exists() and p.read_bytes()!=content:raise ValueError('Frozen selection changed')
 if not p.exists():p.write_bytes(content)
prov={k:v for k,v in manifest.items() if k not in ['artifact','artifact_sha256','finalization_script_hash','provenance_scope']}
prov.update(flags,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),protocol_hash=sha(protocol),concordance_source_hash=sha(source),selected_top3_hash=sha(out/'selected_top3_frozen.tsv'),selection_rule='top3 abs OOF contribution among enriched_and_used mark_tissue, all families including unresolved; lexical ties; no replacements',selection_freeze_utc=pd.Timestamp.now(tz='UTC').isoformat(),existing_results_known_before_protocol=True,new_literature_searches_before_freeze=0,models_fitted=0)
p=out/'selection.manifest.json'
if not p.exists():p.write_text(json.dumps(prov,indent=2)+'\n')
print(s[['task','rank','mark','tissue_group','assay_coverage','paired_delta','mean_signed_contribution_difference','source_EWAS_PMID','source_EWAS_sample_tissue']].to_string(index=False))
