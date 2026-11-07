"""Analysis-ready supplemental plots and read-only reconstruction artifact audit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from cpg_repr_benchmark.regulatory_mechanistic_attribution import FLAGS, sha, write_json, require_hash


def figures(c):
    c.verify_stage('stop4_concordance', ['ewas_enrichment_attribution_concordance.parquet'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cov=pd.read_parquet(c.out/'assay_coverage.parquet')
    eligible=set(cov.loc[(cov.stratum=='all')&(cov.feature_level=='mark')&cov.eligible,'mark'])
    marks=[m for m in c.config['canonical_plot_marks'] if m in eligible]
    columns=[f'all__{m}__{v}' for m in marks for v in ['breadth','tissue_entropy']]
    p=pd.read_parquet(c.out/'cpg_regulatory_context_profiles.parquet',columns=columns)
    fig,axes=plt.subplots(2,len(marks),figsize=(2.1*len(marks),5),squeeze=False,layout='constrained')
    for j,m in enumerate(marks):
        for i,v in enumerate(['breadth','tissue_entropy']):
            values=p[f'all__{m}__{v}'].dropna()
            axes[i,j].hist(values,bins=np.linspace(0,1,31),color='#0072B2')
            axes[i,j].set_title(m if i==0 else f'{len(values):,} non-NA')
            axes[i,j].set_xlabel(v.replace('_',' '))
    axes[0,0].set_ylabel('CpGs');axes[1,0].set_ylabel('CpGs')
    fig.suptitle('Exploratory post-hoc: term-level biological contexts')
    for ext in ['png','pdf']:fig.savefig(c.out/f'Figure_S1.{ext}',dpi=180)
    plt.close(fig)
    tasks=[t['task'] for t in c.panel()['main_tasks']]
    e=pd.read_parquet(c.out/'ewas_regulatory_enrichment.parquet')
    a=pd.read_parquet(c.out/'ewas_group_attribution_summary.parquet')
    for name,df,value in [('S2',e[(e.stratum=='all')&(e.feature_level=='mark')],'paired_delta'),
                           ('S3',a[a.feature_level=='mark'],'mean_signed_contribution_difference')]:
        matrix=df.pivot(index='task',columns='mark',values=value).reindex(index=tasks,columns=marks)
        limit=max(float(np.nanmax(np.abs(matrix))),1e-8)
        fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
        im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set_xticks(range(len(marks)),marks,rotation=45,ha='right')
        ax.set_yticks(range(len(tasks)),tasks)
        ax.set_title('Exploratory post-hoc: '+('paired occurrence difference' if name=='S2' else 'OOF signed logit contribution difference'))
        fig.colorbar(im,ax=ax)
        for ext in ['png','pdf']:fig.savefig(c.out/f'Figure_{name}.{ext}',dpi=180)
        plt.close(fig)
        # Complete CI/FDR annotations alongside the unsuppressed heatmap cells.
        selected=df[df.mark.isin(marks)].copy()
        selected['ci_excludes_zero']=(selected.ci_lo>0)|(selected.ci_hi<0)
        if name=='S2':selected['q_below_0_05']=selected.q<.05
        selected.to_csv(c.out/f'Figure_{name}_annotations.tsv',sep='\t',index=False)
    c.manifest('figures',{'reporting_code_hash':sha(Path(__file__)), 'display_marks':marks,'task_order':tasks,'significance_filtering':False})


def reconstruction_audit(c):
    base=c.root/'outputs/regulatory_confirmation_v1/benchmark/masking/tcga_array_genomewide'
    arms=['regulatory_histone_dnase','cpgpt_large_locus','deepcpg_dna_locus']
    rows=[]
    registered=yaml.safe_load((c.root/'configs/ewas_v2/ewas_v2_spec_v1.yaml').read_text())['arms']
    for arm in arms:
        for cfg in sorted((base/arm).glob('**/resolved_config.yaml')):
            run=cfg.parent;v=yaml.safe_load(cfg.read_text())
            rep_path=run/'representation_manifest.json'
            rep=json.loads(rep_path.read_text())
            expected=registered['regulatory_histone_dnase_v1' if arm=='regulatory_histone_dnase' else arm]['sha256']
            if rep['provenance']['sha256']!=expected or rep['name']!=arm:
                raise ValueError(f'Reconstruction arm differs from frozen main representation: {run}')
            predictions=sorted(run.glob('evaluation/**/mask_0.50/predictions.npz'))
            metrics=sorted(run.glob('evaluation/**/mask_0.50/metrics.json'))
            rows.append(dict(arm=arm,run=str(run.relative_to(c.root)),seed=v['training']['seed'],
                save_predictions=v.get('evaluation',{}).get('save_predictions',False),
                prediction_files=[str(p.relative_to(c.root)) for p in predictions],
                metrics_files=[str(p.relative_to(c.root)) for p in metrics],
                config_hash=sha(cfg),representation_manifest_hash=sha(rep_path),embedding_store_hash=expected,prediction_hashes={str(p.relative_to(c.root)):sha(p) for p in predictions}))
    available=bool(rows) and all(r['prediction_files'] for r in rows)
    write_json(c.out/'reconstruction_prediction_audit.json',dict(runs=rows,per_cpg_predictions_available=available,
        status='available_requires_paired_coordinate_audit' if available else 'stopped_missing_per_cpg_predictions',
        rerun_needed='No retraining required if frozen checkpoints remain. Re-evaluate the three frozen arms at 50% masking for seeds 17/42/97 with exactly the existing patient/locus splits, panels, target columns, mask seeds and repeats; retain prediction, target, sample_index, target_matrix_column and panel_repeat. Do not replace any primary outputs. GPU inference may be needed; none launched.',
        missing_outputs=[] if available else ['reconstruction_regulatory_breadth_association.parquet','Figure_S4'],gpu_jobs_launched=False))
    c.manifest('reconstruction_audit',{'reporting_code_hash':sha(Path(__file__)), 'subsection_status':'available_requires_paired_coordinate_audit' if available else 'stopped_missing_per_cpg_predictions'})
    return rows


def reconstruction_association(c):
    """Existing paired validation predictions only; no training or inference launched."""
    from cpg_repr_benchmark.bioval_v2_launch.block_bootstrap import RankPlan,weighted_spearman,block_index
    from threadpoolctl import threadpool_limits
    c.verify_stage('stop4_concordance', ['ewas_enrichment_attribution_concordance.parquet'])
    runs=reconstruction_audit(c)
    if not runs or not all(r['prediction_files'] for r in runs):
        return
    by_seed={}
    for r in runs:
        by_seed.setdefault(r['seed'],{})[r['arm']]=r
    if set(by_seed)!={17,42,97} or any(set(v)!={'regulatory_histone_dnase','cpgpt_large_locus','deepcpg_dna_locus'} for v in by_seed.values()):
        raise ValueError('Require exact three main arms and seeds 17/42/97')
    import h5py
    with h5py.File(c.root/'data/methylation/tcga_array_official_full.h5','r') as f:
        matrix_ids=f['cpg_idx'][:]
    sums={arm:np.zeros(len(matrix_ids),float) for arm in ['regulatory_histone_dnase','cpgpt_large_locus','deepcpg_dna_locus']}
    counts=np.zeros(len(matrix_ids),np.int64)
    for seed,arms in sorted(by_seed.items()):
        arrays={}
        for arm,r in arms.items():
            paths=[p for p in r['prediction_files'] if '/validation/seen/' in p]
            if len(paths)!=1:
                raise ValueError('Require one validation/seen prediction artifact per arm/seed')
            with np.load(c.root/paths[0]) as z:
                arrays[arm]={k:z[k] for k in z.files}
        ref=arrays['regulatory_histone_dnase']
        for arm,z in arrays.items():
            for k in ['target','target_matrix_column','sample_index','panel_repeat']:
                if not np.array_equal(z[k],ref[k],equal_nan=True):
                    raise ValueError(f'Reconstruction prediction pairing failed: {seed}/{arm}/{k}')
        columns=ref['target_matrix_column'].ravel()
        for arm,z in arrays.items():
            errors=(z['prediction'].astype(float)-z['target'].astype(float))**2
            if not np.isfinite(errors).all():
                raise ValueError('Nonfinite paired reconstruction errors')
            sums[arm]+=np.bincount(columns,weights=errors.ravel(),minlength=len(matrix_ids))
        counts+=np.bincount(columns,minlength=len(matrix_ids))
    seen=counts>0
    ids=matrix_ids[seen]
    coords=pd.read_parquet(c.out/'cpg_regulatory_context_profiles.parquet',columns=['cpg_idx','chr','pos'])
    coords=coords.set_index('cpg_idx').loc[ids].reset_index()
    eligible=set(pd.read_parquet(c.out/'assay_coverage.parquet').query("stratum=='all' and feature_level=='mark' and eligible").mark)
    marks=[m for m in c.config['canonical_plot_marks'] if m in eligible]
    variables=[f'all__{m}__breadth' for m in marks]+['all__macro_mark_breadth']+[f'all__{m}__tissue_entropy' for m in marks]
    prof=pd.read_parquet(c.out/'cpg_regulatory_context_profiles.parquet',columns=['cpg_idx']+variables).set_index('cpg_idx').loc[ids]
    deltas={arm:(sums[arm][seen]-sums['regulatory_histone_dnase'][seen])/counts[seen] for arm in ['cpgpt_large_locus','deepcpg_dna_locus']}
    loci=coords.assign(n_masked_observations=counts[seen],**{f'delta_MSE__{arm}':d for arm,d in deltas.items()})
    c.table(loci,'reconstruction_per_cpg_advantage.parquet')
    rows=[];deciles=[]
    for variable in variables:
        x=prof[variable].to_numpy();valid=np.isfinite(x)
        if valid.sum()<3 or len(np.unique(x[valid]))<2:
            continue
        ix=block_index(coords.chr.to_numpy()[valid],c.bb.names)
        xp=RankPlan(x[valid]);weight=np.ones(valid.sum())
        for arm,delta in deltas.items():
            yp=RankPlan(delta[valid]);effect=weighted_spearman(xp,yp,weight)
            boot=c.bb.replicates(lambda w:weighted_spearman(xp,yp,w),ix)
            lo,hi=np.nanquantile(boot,[.025,.975])
            rows.append(dict(feature=variable,comparison=arm,mask_fraction=.5,patient_view='validation',locus_view='seen',
                n_loci=int(valid.sum()),spearman=effect,ci_lo=float(lo),ci_hi=float(hi),
                n_valid_bootstrap=int(np.isfinite(boot).sum()),seeds='17,42,97',
                inference='chromosome-block bootstrap; weighted ranks recomputed in every replicate; no locus-level p-values'))
            if variable.endswith('breadth'):
                # Value cutpoints retain ties rather than arbitrarily splitting identical breadths.
                cut=np.unique(np.quantile(x[valid],np.linspace(0,1,11)))
                labels=np.clip(np.searchsorted(cut,x[valid],side='right')-1,0,len(cut)-2)
                for decile in sorted(set(labels)):
                    take=labels==decile;bix=ix[take];dy=delta[valid][take]
                    ns=np.bincount(bix,minlength=22);ss=np.bincount(bix,weights=dy,minlength=22)
                    den=c.bb.mult@ns
                    draws=np.divide(c.bb.mult@ss,den,out=np.full(c.bb.n_boot,np.nan),where=den>0)
                    dl,dh=np.nanquantile(draws,[.025,.975])
                    deciles.append(dict(feature=variable,comparison=arm,decile=int(decile+1),
                        breadth_lo=float(cut[decile]),breadth_hi=float(cut[decile+1]),n_loci=int(take.sum()),
                        mean_delta_MSE=float(dy.mean()),ci_lo=float(dl),ci_hi=float(dh),
                        ties_preserved=True,requested_quantile_bins=10,actual_bins=len(cut)-1))
        print(f'Reconstruction association: {variable}',flush=True)
    c.table(pd.DataFrame(rows),'reconstruction_regulatory_breadth_association.parquet')
    c.table(pd.DataFrame(deciles),'reconstruction_breadth_deciles.parquet')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=pd.DataFrame(deciles);variables=d.feature.unique()
    fig,axes=plt.subplots(2,len(variables),figsize=(2.4*len(variables),6),squeeze=False,layout='constrained')
    for j,var in enumerate(variables):
        for i,arm in enumerate(d.comparison.unique()):
            r=d[(d.feature==var)&(d.comparison==arm)]
            axes[i,j].errorbar(r.decile,r.mean_delta_MSE,yerr=np.vstack([r.mean_delta_MSE-r.ci_lo,r.ci_hi-r.mean_delta_MSE]),fmt='o-',capsize=2)
            axes[i,j].axhline(0,color='gray',lw=.8);axes[i,j].set_title(var.replace('all__','').replace('__',' '))
            axes[i,j].set_xlabel('Breadth quantile (ties retained)')
            if j==0:axes[i,j].set_ylabel(arm+' MSE − H+D MSE')
    fig.suptitle('Exploratory post-hoc; existing validation/seen predictions, 50% masking')
    for ext in ['png','pdf']:fig.savefig(c.out/f'Figure_S4.{ext}',dpi=180)
    plt.close(fig)
    c.manifest('reconstruction_association',{'reporting_code_hash':sha(Path(__file__)), 'n_loci_with_predictions':len(ids),'prediction_pairing_verified':True,
        'matrix_cpg_order_hash':__import__('hashlib').sha256(matrix_ids.tobytes()).hexdigest(),'gpu_jobs_launched':False})
