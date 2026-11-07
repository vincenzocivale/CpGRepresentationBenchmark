"""Synthetic gates plus opt-in real frozen-artifact integration tests."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from cpg_repr_benchmark.regulatory_mechanistic_attribution import (
    collapse_contexts,coverage_table,tissue_descriptors,backproject,paired_statistics,
    BlockBootstrap,freeze_bytes,attribution_groups,FLAGS,Campaign,load_candidate,subset_contexts,bh)


def metadata():
    return pd.DataFrame(dict(candidate_track_index=range(4),biosample_term_name=['K562','K562','liver','brain'],
        regulatory_mark=['H3K27ac','H3K27ac','H3K27ac','DNase'],biosample_type=['cell line']*2+['tissue']*2,
        tissue_group=['immune','immune','liver','brain'],experiment_accession=['a','b','c','d']))


def test_replicate_or_and_unique_contexts():
    X=sparse.csr_matrix([[1,1,0,0],[0,1,1,1]],dtype=np.uint8)
    A,c=collapse_contexts(X,metadata())
    assert A.shape==(2,3)
    assert not c.duplicated(['biosample_term_name','regulatory_mark']).any()
    assert A[0,c.index[c.biosample_term_name=='K562'][0]]==1
    assert A.sum(axis=1).A.ravel().tolist()==[1,3]


def test_assayed_mark_denominator_and_missing_coverage():
    _,c=collapse_contexts(sparse.eye(4,format='csr'),metadata())
    cfg=dict(strata=['all'],minimum_mark_biosamples=2,minimum_tissue_mark_biosamples=2)
    t=coverage_table(c,cfg)
    assert t.query("feature_level=='mark' and mark=='H3K27ac'").assay_coverage.iloc[0]==2
    assert t.query("feature_level=='mark' and mark=='DNase'").assay_coverage.iloc[0]==1
    assert not t.query("mark=='DNase'").eligible.any()
    assert t.query("mark=='DNase' and tissue_group=='liver'").assay_coverage.iloc[0]==0


def test_entropy_no_occurrence_is_na_and_balanced_is_one():
    r=tissue_descriptors(np.array([[0.,0.],[1.,1.],[1.,0.]]),['immune','liver'])
    np.testing.assert_allclose(r['tissue_entropy'][1:],[1,0])
    assert np.isnan(r['tissue_entropy'][0])
    assert r['dominant_tissue'][0] is None
    assert np.isnan(tissue_descriptors(np.ones((2,1)),['only'])['tissue_entropy']).all()


def test_exact_backprojection_and_partition_logit_differences():
    rng=np.random.default_rng(3);X=rng.integers(0,2,(20,4));V=rng.normal(size=(3,4))
    beta=rng.normal(size=3);mu=rng.normal(size=3);sd=np.array([1.,2.,3.]);b=.3
    w,bp=backproject(V,beta,mu,sd,b)
    latent=((X@V.T-mu)/sd)@beta+b
    np.testing.assert_allclose(latent,X@w+bp,atol=1e-12)
    for level in ['mark','tissue','mark_tissue']:
        groups=[g for g in attribution_groups(metadata()) if g[0]==level]
        C=np.column_stack([X[:,g[3]]@w[g[3]] for g in groups])
        np.testing.assert_allclose(C[:10].sum(1)-C[10:].sum(1),latent[:10]-latent[10:],atol=1e-12)
        cols=groups[0][3];masked=X.copy();masked[:,cols]=0
        np.testing.assert_allclose(latent-(((masked@V.T-mu)/sd)@beta+b),C[:,0],atol=1e-12)


def test_chromosome_bootstrap_deterministic_and_zero_discordance_flag():
    bb=BlockBootstrap(np.array(['chr1','chr2']),1000,17)
    r=paired_statistics([1,0,1,0],[0,1,0,0],['chr1','chr1','chr2','chr2'],bb,True)
    assert r==paired_statistics([1,0,1,0],[0,1,0,0],['chr1','chr1','chr2','chr2'],BlockBootstrap(np.array(['chr1','chr2']),1000,17),True)
    assert not r['continuity_correction_used']
    r=paired_statistics([0,0],[0,0],['chr1','chr2'],bb,True)
    assert r['continuity_correction_used'] and not r['OR_estimable']


def test_freeze_is_immutable(tmp_path):
    p=tmp_path/'mapping.yaml';freeze_bytes(p,b'first');freeze_bytes(p,b'first')
    with pytest.raises(ValueError):freeze_bytes(p,b'second')
    assert p.read_bytes()==b'first'


def test_mixed_type_preserved():
    md=metadata();md.loc[1,'biosample_type']='primary cell'
    _,c=collapse_contexts(sparse.eye(4,format='csr'),md)
    assert 'K562' in set(subset_contexts(c,'tissue_primary').biosample_term_name)
    assert 'K562' in set(subset_contexts(c,'cell_line').biosample_term_name)


def test_bh_all_cells():
    np.testing.assert_allclose(bh([.01,.04,.03]),[.03,.04,.04])
    assert FLAGS==dict(analysis_status='exploratory_posthoc',can_change_primary_claim=False,can_change_representation=False,can_change_ewas_panel=False)


@pytest.mark.skipif(os.environ.get('RUN_MECHANISTIC_INTEGRATION')!='1',reason='real 408399-row CSR audit opt-in')
def test_real_candidate_order_all_loci_projection_and_frozen_pairs():
    root=Path(__file__).resolve().parents[1]
    X,ids,Z,V,md,prov=load_candidate(root)
    assert X.shape==(408399,2492)
    assert len(set(ids))==408399
    rows=np.random.default_rng(17).choice(len(ids),50,replace=False)
    beta=np.linspace(-.1,.1,256);mu=Z[rows].mean(0);sd=np.ones(256)
    w,b=backproject(V,beta,mu,sd,0.)
    np.testing.assert_allclose((Z[rows].astype(float)-mu)@beta,X[rows]@w+b,atol=2e-5)
    c=Campaign(root);m=c.panel()
    assert len(m['main_tasks'])==13
    for task in m['main_tasks']:
        pairs,p,n=c.pairs(task)
        assert np.array_equal(ids[p],pairs.positive_cpg_idx)
        assert np.array_equal(ids[n],pairs.background_cpg_idx)


def test_protected_primary_worktree_unchanged():
    import json
    from cpg_repr_benchmark.regulatory_mechanistic_attribution import sha
    root=Path(__file__).resolve().parents[1]
    path=root/'outputs/regulatory_mechanistic_attribution_v1/primary_worktree_snapshot.json'
    if not path.exists():pytest.skip('Campaign worktree snapshot not materialized')
    snapshot=json.loads(path.read_text())
    for p,expected in snapshot['files_sha256'].items():
        assert (root/p).is_file(),p
        assert sha(root/p)==expected,p


@pytest.mark.skipif(os.environ.get('RUN_MECHANISTIC_INTEGRATION')!='1',reason='materialized campaign integration opt-in')
def test_real_profiles_na_denominators_strata_and_fold_training_only():
    import json
    root=Path(__file__).resolve().parents[1];out=root/'outputs/regulatory_mechanistic_attribution_v1'
    profiles=pd.read_parquet(out/'cpg_regulatory_context_profiles.parquet')
    assert len(profiles)==408399 and profiles.cpg_idx.is_unique
    contexts=pd.read_parquet(out/'context_manifest.parquet')
    assert not contexts.duplicated(['biosample_term_name','regulatory_mark']).any()
    coverage=pd.read_parquet(out/'assay_coverage.parquet')
    for r in coverage.itertuples():
        key=f'{r.stratum}__{r.mark}'
        if r.feature_level=='mark':
            column=key+'__breadth';den=key+'__assayed_biosamples'
        else:
            column=key+'__occurrence__'+r.tissue_group;den=key+'__assayed_biosamples__'+r.tissue_group
        assert (profiles[den]==r.assay_coverage).all()
        if r.assay_coverage==0:assert profiles[column].isna().all()
        else:assert profiles[column].between(0,1).all()
    exact=json.loads((out/'float64_backprojection_identity.json').read_text())
    assert exact['n_folds']==65 and exact['max_abs_error']<1e-10
    identity=json.loads((out/'backprojection_identity.json').read_text())
    assert len(identity['folds'])==65
    import h5py
    from sklearn.preprocessing import StandardScaler
    with h5py.File(root/'data/cache/representations/regulatory_histone_dnase__global_svd256__discovery_chr1_19.h5') as h:
        E=h['embedding'][:]; eid=h['cpg_idx'][:]
    rows_for=pd.Series(np.arange(len(eid)),index=eid)
    for r in identity['folds']:
        assert r['refit_vs_frozen_max_abs_error']<1e-9
        assert max(r['masking_max_abs_errors'].values())<1e-10
        z=np.load(out/f"{r['task']}__fold{r['fold']}__weights.npz")
        assert not set(z['train_cpg_idx'])&set(z['test_cpg_idx'])
        fit=StandardScaler().fit(E[rows_for.loc[z['train_cpg_idx']].to_numpy()].astype(float))
        np.testing.assert_allclose(z['scaler_mean'],fit.mean_,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(z['scaler_scale'],fit.scale_,rtol=1e-12,atol=1e-12)
        frozen=np.load(root/'data/cache/representations/regulatory_histone_dnase__global_svd256__discovery_chr1_19.compressor.npz')
        assert np.allclose(z['raw_weights'],frozen['projection'].astype(float).T@(z['beta']/z['scaler_scale']))
    e=pd.read_parquet(out/'ewas_regulatory_enrichment.parquet')
    assert e.task.nunique()==13
    # All coverage-eligible cells crossed with every frozen task; no result-driven selection.
    assert len(e)==13*int(coverage.eligible.sum())
    joined=pd.read_parquet(out/'ewas_enrichment_attribution_concordance.parquet')
    available=joined.assay_coverage.notna()
    assert np.array_equal(joined.loc[available,'assay_coverage'],joined.loc[available,'n_biological_contexts'])
    assert pd.read_parquet(out/'ewas_task_interpretation_audit.parquet').task.nunique()==13
    mapping=out/'biosample_groups_frozen.yaml'
    assert mapping.read_bytes()==(root/'configs/regulatory_mechanistic_attribution_v1/biosample_groups.yaml').read_bytes()
