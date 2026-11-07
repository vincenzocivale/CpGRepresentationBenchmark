#!/usr/bin/env python3
"""Check exact linear algebra on real random raw rows, separating storage rounding."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from cpg_repr_benchmark.regulatory_mechanistic_attribution import Campaign,write_json,sha

c=Campaign(ROOT)
rows=np.random.default_rng(17).choice(len(c.ids),200,replace=False)
raw=c.X[rows].astype(np.float64)
z=raw@c.V.astype(np.float64).T
results=[]
for p in sorted(c.out.glob('*__fold*__weights.npz')):
    w=np.load(p)
    original_intercept=float(w['raw_intercept'])+w['scaler_mean']@(w['beta']/w['scaler_scale'])
    latent=((z-w['scaler_mean'])/w['scaler_scale'])@w['beta']+original_intercept
    analytic=raw@w['raw_weights']+float(w['raw_intercept'])
    np.testing.assert_allclose(latent,analytic,rtol=1e-11,atol=1e-11)
    results.append(dict(weights_file=p.name,max_abs_error=float(np.max(np.abs(latent-analytic)))))
if len(results)!=65:raise ValueError('Expected 65 frozen fold models')
maximum=max(r['max_abs_error'] for r in results)
write_json(c.out/'float64_backprojection_identity.json',dict(n_random_real_rows=200,rng_seed=17,n_folds=65,
    max_abs_error=maximum,folds=results,scope='Float64 raw projection and frozen training-fold probe; excludes float32 embedding storage rounding'))
c.manifest('float64_identity',{'verification_script_hash':sha(Path(__file__)),'max_abs_error':maximum})
print('Float64 latent/raw maximum absolute error:',maximum)
