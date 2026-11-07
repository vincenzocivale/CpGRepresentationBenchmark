#!/usr/bin/env python3
"""Re-render S4 from frozen statistics; never recompute or alter analysis values."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cpg_repr_benchmark.regulatory_mechanistic_attribution import require_hash,sha,write_json
out=ROOT/'outputs/regulatory_mechanistic_attribution_v1'
manifest_path=out/'reconstruction_association.manifest.json'
m=json.loads(manifest_path.read_text())
require_hash(out/'reconstruction_breadth_deciles.parquet',m['outputs_sha256']['reconstruction_breadth_deciles.parquet'])
d=pd.read_parquet(out/'reconstruction_breadth_deciles.parquet')
variables=d.feature.unique();arms=d.comparison.unique()
fig,axes=plt.subplots(2,len(variables),figsize=(20,6.5),squeeze=False,layout='constrained')
for j,var in enumerate(variables):
    for i,arm in enumerate(arms):
        r=d[(d.feature==var)&(d.comparison==arm)]
        axes[i,j].errorbar(r.decile,r.mean_delta_MSE,yerr=np.vstack([r.mean_delta_MSE-r.ci_lo,r.ci_hi-r.mean_delta_MSE]),fmt='o-',capsize=2,markersize=4)
        axes[i,j].axhline(0,color='gray',lw=.8)
        axes[i,j].set_title(var.replace('all__','').replace('__',' ').replace('macro_mark_breadth','Macro mark breadth'))
        axes[i,j].tick_params(labelsize=9)
        if j==0:axes[i,j].set_ylabel(('CpGPT' if arm=='cpgpt_large_locus' else 'DeepCpG')+' MSE − H+D MSE')
fig.supxlabel('Breadth quantile; tied values retained in one bin (fewer than ten bins for some marks)')
fig.suptitle('Exploratory post-hoc; existing validation/seen predictions, 50% masking; chromosome-bootstrap 95% CI')
old={name:m['outputs_sha256'].get(name) for name in ['Figure_S4.png','Figure_S4.pdf']}
for ext in ['png','pdf']:fig.savefig(out/f'Figure_S4.{ext}',dpi=180)
plt.close(fig)
m['figure_style_update']=dict(renderer_hash=sha(Path(__file__)),previous_figure_hashes=old,analysis_values_changed=False)
for name in old:m['outputs_sha256'][name]=sha(out/name)
write_json(manifest_path,m)
