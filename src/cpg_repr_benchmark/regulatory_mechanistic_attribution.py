"""Exploratory post-hoc raw regulatory occurrence and exact OOF attribution.

Never writes to primary benchmark paths. Track selection comes exclusively from the
hash-verified frozen compressor's ordered IDs/columns, never assay filters or row order.
Biosample terms are the best available biological identifiers in this frozen catalog.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cpg_repr_benchmark.bioval_v2_launch.block_bootstrap import BlockBootstrap, block_index

_EXECUTED_SOURCE = Path(__file__).read_bytes()

CAMPAIGN = 'regulatory_mechanistic_attribution_v1'
FLAGS = dict(analysis_status='exploratory_posthoc', can_change_primary_claim=False,
             can_change_representation=False, can_change_ewas_panel=False)
FROZEN = 'configs/frozen/regulatory_histone_dnase_v1.json'
PANEL = 'configs/ewas_v3/main_trait_panel.yaml'
CONFIG = f'configs/{CAMPAIGN}'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def require_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'Frozen hash mismatch: {path}: {actual} != {expected}')
    return actual


def write_json(path, value):
    Path(path).write_text(json.dumps({**FLAGS, **value}, indent=2, allow_nan=False) + '\n')


def freeze_bytes(path, content):
    path = Path(path)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f'Frozen campaign artifact changed: {path}')
    if not path.exists():
        path.write_bytes(content)


def collapse_contexts(X, metadata):
    keys = list(zip(metadata.biosample_term_name, metadata.regulatory_mark, strict=True))
    unique = sorted(set(keys))
    lookup = {key: i for i, key in enumerate(unique)}
    group = np.array([lookup[k] for k in keys])
    incidence = sparse.csr_matrix((np.ones(len(group), np.int32), (np.arange(len(group)), group)),
                                  shape=(len(group), len(unique)))
    A = X.astype(np.int32) @ incidence
    A.data[:] = 1
    A = A.astype(np.uint8)
    rows = []
    for i, (bio, mark) in enumerate(unique):
        tracks = metadata.iloc[np.flatnonzero(group == i)]
        for field in ('tissue_group',):
            if tracks[field].nunique() != 1:
                raise ValueError(f'Inconsistent {field}: {bio}')
        rows.append(dict(context_index=i, biosample_term_name=bio, regulatory_mark=mark,
                         biosample_type='|'.join(sorted(tracks.biosample_type.unique())), tissue_group=tracks.tissue_group.iloc[0],
                         n_tracks=len(tracks), n_experiments=tracks.experiment_accession.nunique(),
                         candidate_track_indices=json.dumps(tracks.candidate_track_index.tolist())))
    return A, pd.DataFrame(rows)


def load_candidate(root):
    root = Path(root)
    frozen = json.loads((root / FROZEN).read_text())
    paths = frozen['path_convention']
    for key in ('compressor_json', 'compressor_npz', 'store_h5', 'store_manifest_json'):
        require_hash(root / paths[key], frozen['file_sha256'][key])
    catalog_hash = require_hash(root / frozen['catalog']['path'], frozen['catalog']['sha256'])
    comp = json.loads((root / paths['compressor_json']).read_text())
    canonical = json.dumps(comp, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest() != frozen['compressor_manifest_hash']:
        raise ValueError('Compressor manifest mismatch')
    with np.load(root / paths['compressor_npz'], allow_pickle=False) as z:
        ids, columns, V = z['track_ids'].astype(str), z['columns'].astype(np.int64), z['projection'].copy()
        if not np.all(z['weights'] == 1):
            raise ValueError('Expected unweighted binary linear candidate')
    if array_sha(columns) != frozen['feature_set']['feature_columns_sha256']:
        raise ValueError('Candidate column order mismatch')
    catalog = pd.read_csv(root / frozen['catalog']['path'], sep='\t', keep_default_na=False)
    if catalog.track_id.duplicated().any() or len(set(ids)) != len(ids):
        raise ValueError('Duplicate track IDs')
    # Explicit ID lookup, with separate verification of stored column identity.
    selected = catalog.set_index('track_id', drop=False).loc[ids].reset_index(drop=True)
    if not np.array_equal(catalog.iloc[columns].track_id.to_numpy(str), ids):
        raise ValueError('Candidate ID/CSR column identity mismatch')
    counts = selected.encode_assay.value_counts().to_dict()
    if counts != {'Histone ChIP-seq': 1959, 'DNase-seq': 533} or V.shape != (256, 2492):
        raise ValueError(f'Wrong candidate: {counts}, {V.shape}')
    source = root / frozen['source_store']['path']
    with h5py.File(source, 'r') as f:
        # Only these three fields are ever accessed in the functional-feature store.
        arrays = {k: f[k][:] for k in ('cpg_idx', 'track_indptr', 'track_indices')}
    for k, a in arrays.items():
        if array_sha(a) != comp['source_store'][f'{k}_sha256']:
            raise ValueError(f'Raw CSR hash/order mismatch: {k}')
    loci = arrays['cpg_idx']
    if len(loci) != 408399 or len(np.unique(loci)) != len(loci):
        raise ValueError('Expected exactly 408399 unique CpGs')
    X = sparse.csr_matrix((np.ones(len(arrays['track_indices']), np.uint8), arrays['track_indices'],
                           arrays['track_indptr']), shape=(len(loci), comp['source_store']['n_tracks']))[:, columns]
    X.sum_duplicates()
    X.data[:] = 1
    with h5py.File(root / paths['store_h5'], 'r') as f:
        if not np.array_equal(f['cpg_idx'][:], loci):
            raise ValueError('Embedding CpG order mismatch')
        Z = f['embedding'][:]
    sample = np.random.default_rng(17).choice(len(loci), 200, replace=False)
    err = float(np.max(np.abs(X[sample] @ V.T - Z[sample])))
    if err > frozen['verification']['sample_tolerance']:
        raise ValueError(f'Raw candidate projection mismatch: {err}')
    provenance = dict(candidate_representation_manifest_hash=sha(root / FROZEN),
                      raw_CSR_store_hash=sha(source), ENCODE_metadata_catalog_hash=catalog_hash,
                      selected_candidate_track_IDs_hash=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                      SVD_components_hash=array_sha(V), candidate_retransform_max_abs_error=err)
    return X, loci, Z, V, selected, provenance


class Campaign:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.out = self.root / 'outputs' / CAMPAIGN
        self.out.mkdir(parents=True, exist_ok=True)
        self.config = yaml.safe_load((self.root / CONFIG / 'analysis.yaml').read_text())
        freeze_bytes(self.out / 'analysis_frozen.yaml', (self.root / CONFIG / 'analysis.yaml').read_bytes())
        self.mapping_path = self.root / CONFIG / 'biosample_groups.yaml'
        freeze_bytes(self.out / 'biosample_groups_frozen.yaml', self.mapping_path.read_bytes())
        self.X, self.ids, self.Z, self.V, self.catalog, self.provenance = load_candidate(self.root)
        self.provenance.update(FLAGS, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
            cwd=self.root, text=True).strip(), biosample_group_mapping_hash=sha(self.mapping_path),
            bootstrap_seed=self.config['bootstrap_seed'], analysis_config_hash=sha(self.root / CONFIG / 'analysis.yaml'),
            EWAS_pair_manifest_hash=sha(self.root / PANEL),
            )
        frozen_provenance = self.out / 'inputs_frozen.json'
        content = json.dumps(self.provenance, sort_keys=True, indent=2).encode() + b'\n'
        freeze_bytes(frozen_provenance, content)
        self.bb = BlockBootstrap(np.array(sorted(f'chr{i}' for i in range(1, 23))),
                                 self.config['bootstrap_replicates'], self.config['bootstrap_seed'])
        draws = pd.read_csv(self.root / 'data/registry/ewas_v3/chromosome_bootstrap_multiplicities.csv').to_numpy()
        if not np.array_equal(draws, self.bb.draws):
            raise ValueError('Frozen chromosome bootstrap draw mismatch')
        self.position = pd.Series(np.arange(len(self.ids)), index=self.ids)
        self.verify_primary_files()

    def verify_primary_files(self):
        path = self.out / 'primary_worktree_snapshot.json'
        if path.exists():
            for name, digest in json.loads(path.read_text())['files_sha256'].items():
                require_hash(self.root / name, digest)

    def verify_stage(self, stage, names):
        manifest = json.loads((self.out / f'{stage}.manifest.json').read_text())
        for name in names:
            require_hash(self.out / name, manifest['outputs_sha256'][name])
        for key in ('candidate_representation_manifest_hash','raw_CSR_store_hash','ENCODE_metadata_catalog_hash','selected_candidate_track_IDs_hash','biosample_group_mapping_hash','EWAS_pair_manifest_hash','SVD_components_hash','analysis_config_hash'):
            if manifest[key] != self.provenance[key]:
                raise ValueError(f'Stage input identity changed: {stage}/{key}')

    def manifest(self, stage, extra=None):
        self.verify_primary_files()
        executed_hash = hashlib.sha256(_EXECUTED_SOURCE).hexdigest()
        archive = self.out / f'executed_source__{executed_hash[:12]}.py'
        freeze_bytes(archive, _EXECUTED_SOURCE)
        outputs = {p.name: sha(p) for p in self.out.iterdir() if p.is_file() and not p.name.endswith('.manifest.json')}
        write_json(self.out / f'{stage}.manifest.json', {**self.provenance, 'code_hash': executed_hash, 'executed_source_archive': archive.name, 'stage': stage,
                    'outputs_sha256': outputs, **(extra or {})})

    def table(self, frame, name):
        frame = frame.assign(**FLAGS)
        frame.to_parquet(self.out / name, index=False)

    def metadata(self):
        c = self.catalog
        mapping = yaml.safe_load(self.mapping_path.read_text())['mapping']
        if set(mapping) != set(c.encode_biosample):
            raise ValueError('Mapping must cover exactly the frozen biosamples')
        md = pd.DataFrame(dict(candidate_track_index=np.arange(len(c)), source_track_index=c.track_index,
            source_store_column=np.load(self.root / json.loads((self.root / FROZEN).read_text())['path_convention']['compressor_npz'])['columns'],
            track_id=c.track_id, file_accession=c.file_accession, assay=c.encode_assay,
            histone_mark=np.where(c.encode_assay == 'DNase-seq', '', c.encode_target),
            regulatory_mark=np.where(c.encode_assay == 'DNase-seq', 'DNase', c.encode_target),
            encode_target=c.encode_target, biosample_term_name=c.encode_biosample,
            biosample_type=c.encode_biosample_class, biosample_accession='', organ_metadata='',
            experiment_accession=c.encode_accession, biological_replicates=c.biological_replicates,
            technical_replicates=c.technical_replicates, replication_type=c.encode_replication_type,
            tissue_group=[mapping[b]['group'] for b in c.encode_biosample]))
        if (md.regulatory_mark == '').any() or (md.biosample_term_name == '').any():
            raise ValueError('Missing context identity')
        freeze_bytes(self.out / 'track_metadata_frozen.tsv', md.assign(**FLAGS).to_csv(sep='\t', index=False).encode())
        self.md = md
        self.A, self.contexts = collapse_contexts(self.X, md)
        sparse.save_npz(self.out / 'biological_context_matrix.npz', self.A)
        self.table(self.contexts, 'context_manifest.parquet')
        audit = dict(n_loci=len(self.ids), n_candidate_tracks=len(md),
            n_unique_histone_marks=md.loc[md.assay == 'Histone ChIP-seq', 'regulatory_mark'].nunique(),
            n_unique_biosamples=md.biosample_term_name.nunique(), n_contexts=len(self.contexts),
            tracks_per_mark=md.regulatory_mark.value_counts().to_dict(),
            tracks_per_biosample=md.biosample_term_name.value_counts().to_dict(),
            biosample_type_tracks=md.biosample_type.value_counts().to_dict(),
            biosample_type_unique_terms=md[['biosample_term_name','biosample_type']].drop_duplicates().biosample_type.value_counts().to_dict(),
            tissue_group_biosamples=md[['biosample_term_name','tissue_group']].drop_duplicates().tissue_group.value_counts().to_dict(),
            biological_replicate_metadata_counts=md.biological_replicates.value_counts().to_dict(),
            technical_replicate_metadata_counts=md.technical_replicates.value_counts().to_dict(),
            context_track_redundancy_histogram=self.contexts.n_tracks.value_counts().to_dict(),
            missing_metadata={k: int((md[k] == '').sum()) for k in md},
            mixed_type_contexts=self.contexts.loc[self.contexts.biosample_type.str.contains('|',regex=False),['biosample_term_name','regulatory_mark','biosample_type']].to_dict('records'),
            identity_limitation='Biosample terms; accession/donor/organ ontology unavailable; not independent donor counts',
            clean=True)
        coverage = coverage_table(self.contexts, self.config)
        self.table(coverage, 'assay_coverage.parquet')
        audit['marks_passing_all_biosample_gate'] = coverage.loc[(coverage.stratum == 'all') & (coverage.feature_level == 'mark') & coverage.eligible, 'mark'].tolist()
        audit['marks_failing_all_biosample_gate'] = coverage.loc[(coverage.stratum == 'all') & (coverage.feature_level == 'mark') & ~coverage.eligible, 'mark'].tolist()
        write_json(self.out / 'metadata_audit.json', audit)
        self.manifest('stop1_metadata_contexts', {'audit_clean': True})
        return audit

    def ensure_metadata(self):
        # Rebuild and validate deterministically before every dependent stage.
        return self.metadata()

    def profiles(self):
        self.ensure_metadata()
        coords = pd.read_parquet(self.root / 'outputs/encode_atlas_v1/loci.parquet', columns=['cpg_idx','chr','pos'])
        coords = coords.set_index('cpg_idx').loc[self.ids].reset_index()
        if len(coords) != 408399:
            raise ValueError('Incomplete coordinates')
        coverage = coverage_table(self.contexts, self.config)
        cols = {}; features = []; long_writer = None
        import pyarrow as pa
        import pyarrow.parquet as pq
        try:
            for stratum in self.config['strata']:
                ctx = subset_contexts(self.contexts, stratum)
                if stratum == 'all':
                    stratum_A = self.A
                else:
                    allowed = ['tissue','primary cell'] if stratum == 'tissue_primary' else ['cell line']
                    mask = self.md.biosample_type.isin(allowed)
                    local_A, local_ctx = collapse_contexts(self.X[:,mask.to_numpy()], self.md[mask])
                    target = {(r.biosample_term_name,r.regulatory_mark):r.context_index for r in self.contexts.itertuples()}
                    remap = [target[(r.biosample_term_name,r.regulatory_mark)] for r in local_ctx.itertuples()]
                    transfer = sparse.csr_matrix((np.ones(len(remap)),(np.arange(len(remap)),remap)),shape=(len(remap),len(self.contexts)))
                    stratum_A = local_A @ transfer
                for mark in sorted(self.contexts.regulatory_mark.unique()):
                    marked = ctx[ctx.regulatory_mark == mark]
                    n = len(marked)
                    prefix = f'{stratum}__{mark}'
                    counts = np.asarray(stratum_A[:, marked.context_index].sum(axis=1)).ravel()
                    breadth = counts.astype(np.float32) / n if n else np.full(len(self.ids), np.nan, np.float32)
                    cols[prefix + '__breadth'] = breadth
                    cols[prefix + '__positive_contexts'] = counts
                    cols[prefix + '__assayed_biosamples'] = np.full(len(self.ids), n, np.int32)
                    eligible = n >= self.config['minimum_mark_biosamples']
                    if eligible:
                        features.append((stratum, 'mark', mark, '', n, breadth))
                    tissue_values = []; tissues = []
                    for tissue in sorted(self.contexts.tissue_group.unique()):
                        tc = marked[marked.tissue_group == tissue]
                        den = len(tc)
                        occ = np.asarray(stratum_A[:, tc.context_index].sum(axis=1)).ravel().astype(np.float32) / den if den else np.full(len(self.ids), np.nan, np.float32)
                        cell_eligible = den >= self.config['minimum_tissue_mark_biosamples']
                        cols[prefix + '__occurrence__' + tissue] = occ
                        cols[prefix + '__assayed_biosamples__' + tissue] = np.full(len(self.ids), den, np.int32)
                        if cell_eligible:
                            features.append((stratum, 'mark_tissue', mark, tissue, den, occ))
                            if tissue != 'other_unresolved':
                                tissues.append(tissue); tissue_values.append(occ)
                        # Stream complete cells, including unassayed cells as NA, without materializing the long table.
                        long = pd.DataFrame(dict(cpg_idx=self.ids, stratum=stratum, mark=mark,
                            tissue_group=tissue, occurrence=occ, assayed_biosamples=den, eligible=cell_eligible, **FLAGS))
                        tab = pa.Table.from_pandas(long, preserve_index=False)
                        if long_writer is None:
                            long_writer = pq.ParquetWriter(self.out / 'cpg_mark_tissue_occurrence.parquet', tab.schema, compression='zstd')
                        long_writer.write_table(tab)
                    descr = tissue_descriptors(np.column_stack(tissue_values) if tissue_values else np.empty((len(self.ids), 0)), tissues)
                    for k, v in descr.items():
                        cols[prefix + '__' + k] = v
                eligible_breadths = [v for st, level, _, _, _, v in features if st == stratum and level == 'mark']
                cols[f'{stratum}__macro_mark_breadth'] = np.mean(eligible_breadths, axis=0) if eligible_breadths else np.full(len(self.ids), np.nan)
        finally:
            if long_writer is not None:
                long_writer.close()
        frame = pd.concat([coords, pd.DataFrame(cols)], axis=1)
        frame['macro_mark_breadth'] = frame['all__macro_mark_breadth']
        self.table(frame, 'cpg_regulatory_context_profiles.parquet')
        self.features = features
        self.manifest('profiles', {'n_loci': len(frame), 'entropy_excludes_unresolved': True})
        return frame

    def panel(self):
        m = yaml.safe_load((self.root / PANEL).read_text())
        committed = subprocess.check_output(['git','show',f"{m['freeze_tag']}:{PANEL}"], cwd=self.root)
        if committed != (self.root / PANEL).read_bytes() or len(m['main_tasks']) != 13:
            raise ValueError('Frozen 13-task panel mismatch')
        for p, digest in {**m['artifact_sha256'], **m['provenance_sha256']}.items():
            require_hash(self.root / p, digest)
        for task in m['main_tasks']:
            s = task['sets']['primary']
            if s['p_strictly_less_than'] != 1e-4:
                raise ValueError('Positive threshold changed')
            require_hash(self.root / s['positive_set'], s['positive_sha256'])
        return m

    def pairs(self, task):
        spec = task['sets']['primary']['matching']['main']
        require_hash(self.root / spec['path'], spec['sha256'])
        pairs = pd.read_csv(self.root / spec['path'])
        if len(pairs) != spec['n_matched_positives']:
            raise ValueError('Pair count mismatch')
        p = self.position.loc[pairs.positive_cpg_idx].to_numpy()
        n = self.position.loc[pairs.background_cpg_idx].to_numpy()
        return pairs, p, n

    def enrichment(self):
        self.verify_stage('profiles', ['cpg_regulatory_context_profiles.parquet', 'cpg_mark_tissue_occurrence.parquet'])
        if not hasattr(self, 'features'):
            self.ensure_metadata()
            frame = pd.read_parquet(self.out / 'cpg_regulatory_context_profiles.parquet')
            if not np.array_equal(frame.cpg_idx, self.ids):
                raise ValueError('Profile order mismatch')
            self.features = []
            cov = coverage_table(self.contexts, self.config)
            for r in cov[cov.eligible].itertuples():
                key = f'{r.stratum}__{r.mark}__breadth' if r.feature_level == 'mark' else f'{r.stratum}__{r.mark}__occurrence__{r.tissue_group}'
                self.features.append((r.stratum,r.feature_level,r.mark,r.tissue_group,r.assay_coverage,frame[key].to_numpy()))
        rows = []
        for task in self.panel()['main_tasks']:
            pairs, p, n = self.pairs(task)
            for st, level, mark, tissue, den, values in self.features:
                stats = paired_statistics(values[p], values[n], pairs.chromosome, self.bb, binary=True)
                rows.append(dict(task=task['task'],category=task['category'],stratum=st,feature_level=level,
                                 mark=mark,tissue_group=tissue,assay_coverage=den,**stats))
        result = pd.DataFrame(rows)
        result['q'] = np.nan
        # Separate prespecified sensitivity strata and feature-level families; all 13 tasks within each.
        for _, ix in result.groupby(['stratum','feature_level']).groups.items():
            result.loc[ix, 'q'] = bh(result.loc[ix,'p'].to_numpy())
        self.table(result, 'ewas_regulatory_enrichment.parquet')
        self.manifest('stop2_occurrence_enrichment', {'effect_summary': result.groupby(['stratum','feature_level']).paired_delta.agg(['min','max']).reset_index().to_dict('records')})
        return result

    def attribution(self):
        self.verify_stage('stop2_occurrence_enrichment', ['ewas_regulatory_enrichment.parquet'])
        self.ensure_metadata()
        panel = self.panel()
        contract = panel['evaluation_contract_from_ewas_v2']['probe']
        summaries = []; identity = []; oof_writer = None
        import pyarrow as pa
        import pyarrow.parquet as pq
        from threadpoolctl import threadpool_limits
        try:
            for task in panel['main_tasks']:
                pairs, p, n = self.pairs(task)
                name = task['task']; count = len(pairs)
                endpoint = self.root / 'outputs/ewas_v3' / panel['freeze_tag'] / 'primary/main/arms/regulatory_histone_dnase_v1' / name
                e = json.loads((endpoint / 'endpoint.json').read_text())
                if e['status'] != 'complete' or e.get('n_nonconverged_fits',0):
                    raise ValueError(f'Attribution unavailable for frozen endpoint: {name}')
                if e['pairs_sha256'] != task['sets']['primary']['matching']['main']['sha256']:
                    raise ValueError('Endpoint pair mismatch')
                require_hash(endpoint / 'oof.parquet', e['oof_sha256'])
                original = pd.read_parquet(endpoint / 'oof.parquet')
                loci_rows = np.r_[p,n]; fold = np.tile(pairs.outer_fold.to_numpy(), 2)
                y = np.r_[np.ones(count,int), np.zeros(count,int)]
                if not np.array_equal(original.cpg_idx, self.ids[loci_rows]) or not np.array_equal(original.fold, fold):
                    raise ValueError('OOF row/fold mismatch')
                groups = attribution_groups(self.md)
                contrib = np.zeros((2 * count, len(groups)), np.float64)
                reconstructed = np.full(2 * count, np.nan)
                for f in range(5):
                    tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                    if set(original.chrom.iloc[tr]) & set(original.chrom.iloc[te]):
                        raise ValueError('Chromosome leakage')
                    checkpoint = np.load(endpoint / f'outer_fold_{f}.npz')
                    if not np.array_equal(checkpoint['test_rows'], te):
                        raise ValueError('Fold checkpoint rows changed')
                    C = float(checkpoint['C'])
                    if C not in contract['C_grid']:
                        raise ValueError('C outside frozen grid')
                    # Reuse the exact frozen TRAINING-selected C. No new tuning or all-locus model.
                    Z = self.Z[loci_rows]
                    with threadpool_limits(limits=4):
                        scaler = StandardScaler().fit(Z[tr].astype(np.float64))
                        model = LogisticRegression(penalty='l2',solver='lbfgs',C=C,max_iter=contract['max_iter'],class_weight=None,random_state=17)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always', ConvergenceWarning)
                            model.fit(scaler.transform(Z[tr].astype(np.float64)), y[tr])
                        if any(issubclass(w.category,ConvergenceWarning) for w in caught):
                            raise ValueError('Nonconverged attribution refit')
                    latent = model.decision_function(scaler.transform(Z[te].astype(np.float64)))
                    np.testing.assert_allclose(latent, checkpoint['scores'], rtol=1e-9, atol=1e-9)
                    w, intercept = backproject(self.V, model.coef_[0], scaler.mean_, scaler.scale_, model.intercept_[0])
                    raw = self.X[loci_rows[te]]
                    score = raw @ w + intercept
                    # float32 stored embeddings require a roundoff-aware check, not bit equality.
                    err = float(np.max(np.abs(score - latent)))
                    np.testing.assert_allclose(score, latent, rtol=2e-5, atol=2e-5)
                    reconstructed[te] = score
                    for gi, (_,_,_,columns,_) in enumerate(groups):
                        contrib[te,gi] = raw[:,columns] @ w[columns]
                    sample = np.arange(min(10,len(te)))
                    masking_errors = {}
                    for mark in self.config['masking_check_marks']:
                        columns = np.flatnonzero(self.md.regulatory_mark.to_numpy() == mark)
                        if not len(columns):
                            continue
                        xs = raw[sample].astype(np.float64).toarray()
                        baseline = model.decision_function(scaler.transform(xs @ self.V.astype(np.float64).T))
                        xs[:,columns] = 0
                        masked = model.decision_function(scaler.transform(xs @ self.V.astype(np.float64).T))
                        analytical = raw[sample][:,columns] @ w[columns]
                        np.testing.assert_allclose(baseline-masked, analytical, rtol=1e-10, atol=1e-10)
                        masking_errors[mark] = float(np.max(np.abs(baseline-masked-analytical)))
                    identity.append(dict(task=name,fold=f,n_train=len(tr),n_test=len(te),C=C,
                        latent_vs_raw_max_abs_error=err,refit_vs_frozen_max_abs_error=float(np.max(np.abs(latent-checkpoint['scores']))),
                        masking_max_abs_errors=masking_errors))
                    np.savez(self.out / f'{name}__fold{f}__weights.npz',raw_weights=w,raw_intercept=intercept,
                        scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,beta=model.coef_[0],
                        train_cpg_idx=self.ids[loci_rows[tr]],test_cpg_idx=self.ids[loci_rows[te]],fold=f,C=C,
                        analysis_status=FLAGS['analysis_status'],can_change_primary_claim=False,
                        can_change_representation=False,can_change_ewas_panel=False)
                for level in ('mark','tissue','mark_tissue'):
                    gi = [j for j,g in enumerate(groups) if g[0] == level]
                    delta = (contrib[:count,gi] - contrib[count:,gi]).sum(axis=1)
                    np.testing.assert_allclose(delta,reconstructed[:count]-reconstructed[count:],atol=1e-10,rtol=1e-10)
                for j,(level,mark,tissue,columns,ncontexts) in enumerate(groups):
                    a,b = contrib[:count,j],contrib[count:,j]
                    stats = paired_statistics(a,b,pairs.chromosome,self.bb)
                    summaries.append(dict(task=name,category=task['category'],feature_level=level,mark=mark,
                        tissue_group=tissue,group_size=len(columns),n_biological_contexts=ncontexts,
                        mean_signed_contribution_difference=stats['paired_delta'],ci_lo=stats['ci_lo'],ci_hi=stats['ci_hi'],
                        n_pairs=count,fraction_positive_difference=float(np.mean(a>b)),
                        contribution_per_biological_context=stats['paired_delta']/ncontexts,
                        normalized_ci_lo=stats['ci_lo']/ncontexts,normalized_ci_hi=stats['ci_hi']/ncontexts))
                    table = pd.DataFrame(dict(task=name,pair_id=np.tile(pairs.pair_id.to_numpy() if 'pair_id' in pairs else np.arange(count),2),
                        cpg_idx=self.ids[loci_rows],y=y,fold=fold,chromosome=original.chrom,
                        feature_level=level,mark=mark,tissue_group=tissue,contribution=contrib[:,j],
                        contribution_per_biological_context=contrib[:,j]/ncontexts,**FLAGS))
                    tab = pa.Table.from_pandas(table,preserve_index=False)
                    if oof_writer is None:
                        oof_writer = pq.ParquetWriter(self.out/'ewas_oof_backprojected_attribution.parquet',tab.schema,compression='zstd')
                    oof_writer.write_table(tab)
                print(f'Attribution {name}: identity checked on all OOF rows',flush=True)
        finally:
            if oof_writer is not None:
                oof_writer.close()
        self.table(pd.DataFrame(summaries),'ewas_group_attribution_summary.parquet')
        write_json(self.out/'backprojection_identity.json',dict(folds=identity,
            tolerance='stored float32 embedding: atol=rtol=2e-5; float64 analytic masking: 1e-10'))
        self.manifest('stop3_exact_attribution', {'max_abs_error':max(r['latent_vs_raw_max_abs_error'] for r in identity)})
        return identity

    def concordance(self):
        self.verify_stage('stop3_exact_attribution', ['ewas_group_attribution_summary.parquet','backprojection_identity.json'])
        self.verify_stage('stop2_occurrence_enrichment', ['ewas_regulatory_enrichment.parquet'])
        e = pd.read_parquet(self.out/'ewas_regulatory_enrichment.parquet')
        a = pd.read_parquet(self.out/'ewas_group_attribution_summary.parquet')
        e = e[e.stratum == 'all'].drop(columns=list(FLAGS))
        a = a.drop(columns=list(FLAGS))
        merged = e.merge(a,on=['task','category','feature_level','mark','tissue_group'],how='outer',suffixes=('_occurrence','_contribution'),validate='one_to_one')
        available = merged.ci_lo_occurrence.notna() & merged.ci_lo_contribution.notna()
        enriched,used = merged.ci_lo_occurrence > 0,merged.ci_lo_contribution > 0
        merged['classification'] = np.select([~available,enriched & used,enriched & ~used,~enriched & used],
            ['not_evaluable','enriched_and_used','enriched_not_used','not_enriched_but_used'],default='neither')
        merged['interpretation_rule'] = 'positive 95% CI lower bounds; absence of support is not evidence of absence; descriptive, noncausal'
        self.table(merged,'ewas_enrichment_attribution_concordance.parquet')
        # Every task stays in the interpretation audit, including high-AUROC tasks
        # without any supported resolved tissue-specific concordance.
        main = pd.read_csv(self.root / 'outputs/ewas_v3' / self.panel()['freeze_tag'] / 'main_results.csv')
        main = main[main.representation == 'regulatory_histone_dnase_v1'].set_index('task')
        task_rows = []
        for task in self.panel()['main_tasks']:
            cells = merged[(merged.task == task['task']) & (merged.feature_level == 'mark_tissue') & (merged.tissue_group != 'other_unresolved')]
            supported = cells[cells.classification == 'enriched_and_used']
            task_rows.append(dict(task=task['task'], category=task['category'],
                main_AUROC=float(main.loc[task['task'],'AUROC']),
                n_eligible_resolved_tissue_mark_cells=int(cells.ci_lo_occurrence.notna().sum()),
                n_resolved_tissue_mark_enriched_and_used=len(supported),
                interpretation_status='supported_regulatory_occurrence_and_usage_requires_disease_context_review' if len(supported) else 'no_supported_tissue_specific_concordance',
                disease_context_review='not_performed; no biological explanation forced',
                supported_groups=json.dumps(supported[['mark','tissue_group']].to_dict('records'))))
        self.table(pd.DataFrame(task_rows),'ewas_task_interpretation_audit.parquet')
        self.manifest('stop4_concordance')
        return merged


def subset_contexts(contexts,stratum):
    if stratum == 'all':
        return contexts
    if stratum == 'tissue_primary':
        return contexts[contexts.biosample_type.map(lambda x: bool(set(x.split('|')) & {'tissue','primary cell'}))]
    if stratum == 'cell_line':
        return contexts[contexts.biosample_type.map(lambda x: 'cell line' in x.split('|'))]
    raise ValueError(stratum)


def coverage_table(contexts,config):
    rows=[]
    for st in config['strata']:
        ctx=subset_contexts(contexts,st)
        for mark in sorted(contexts.regulatory_mark.unique()):
            mc=ctx[ctx.regulatory_mark == mark]
            rows.append(dict(stratum=st,feature_level='mark',mark=mark,tissue_group='',assay_coverage=len(mc),eligible=len(mc)>=config['minimum_mark_biosamples']))
            for tissue in sorted(contexts.tissue_group.unique()):
                n=int((mc.tissue_group == tissue).sum())
                rows.append(dict(stratum=st,feature_level='mark_tissue',mark=mark,tissue_group=tissue,assay_coverage=n,eligible=n>=config['minimum_tissue_mark_biosamples']))
    return pd.DataFrame(rows)


def tissue_descriptors(occ,tissues):
    n,T=occ.shape
    total=occ.sum(axis=1)
    positive=total > 0
    entropy=np.full(n,np.nan)
    dominant=np.full(n,None,dtype=object)
    maximum=np.full(n,np.nan);gap=np.full(n,np.nan)
    if T:
        maximum[positive]=occ[positive].max(axis=1)
        dominant[positive]=np.asarray(tissues)[occ[positive].argmax(axis=1)]
        ordered=np.sort(occ,axis=1)
        if T>=2:
            gap[positive]=ordered[positive,-1]-ordered[positive,-2]
            p=np.divide(occ,total[:,None],out=np.zeros_like(occ),where=total[:,None]>0)
            logp=np.log(p,out=np.zeros_like(p),where=p>0)
            entropy[positive]=-(p*logp).sum(axis=1)[positive]/np.log(T)
    return dict(tissue_entropy=entropy,dominant_tissue=dominant,max_tissue_occurrence=maximum,
                top1_minus_top2_occurrence=gap,number_positive_tissue_groups=(occ>0).sum(axis=1),
                entropy_assayed_tissue_groups=np.full(n,T))


def paired_statistics(positive,control,chrom,bb,binary=False):
    a,b=np.asarray(positive),np.asarray(control)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not len(a):
        raise ValueError('Eligible paired endpoint must be finite and nonempty')
    ix=block_index(chrom,bb.names)
    den=np.bincount(ix,minlength=len(bb.names))
    sums=np.bincount(ix,weights=a-b,minlength=len(bb.names))
    totals=bb.mult @ den
    boot=np.divide(bb.mult@sums,totals,out=np.full(bb.n_boot,np.nan),where=totals>0)
    valid=boot[np.isfinite(boot)]
    lo,hi=np.quantile(valid,[.025,.975])
    p=min(1.,2*min((1+(valid<=0).sum())/(1+len(valid)),(1+(valid>=0).sum())/(1+len(valid))))
    result=dict(n_pairs=len(a),mean_positive=float(a.mean()),mean_control=float(b.mean()),
                paired_delta=float((a-b).mean()),ci_lo=float(lo),ci_hi=float(hi),p=float(p),
                n_valid_bootstrap=len(valid))
    if binary:
        forward=(a>0)&(b==0);reverse=(a==0)&(b>0)
        u,v=int(forward.sum()),int(reverse.sum())
        correction=u==0 or v==0
        add=.5 if correction else 0.
        odds=(u+add)/(v+add)
        ub=bb.mult @ np.bincount(ix,weights=forward,minlength=len(bb.names))
        vb=bb.mult @ np.bincount(ix,weights=reverse,minlength=len(bb.names))
        cb=np.where((ub==0)|(vb==0),.5,0.)
        ob=(ub+cb)/(vb+cb)
        ol,oh=np.quantile(ob[totals>0],[.025,.975])
        result.update(matched_OR=float(odds),OR_ci_lo=float(ol),OR_ci_hi=float(oh),
                      continuity_correction_used=bool(correction),discordant_positive_only=u,
                      discordant_control_only=v,OR_estimable=bool(u+v),
                      bootstrap_OR_correction_replicates=int((cb>0).sum()))
    return result


def bh(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);valid=np.flatnonzero(np.isfinite(p))
    order=valid[np.argsort(p[valid],kind='stable')]
    out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return out


def backproject(V,beta,mu,sigma,intercept):
    scaled=np.asarray(beta,float)/np.asarray(sigma,float)
    return np.asarray(V,float).T @ scaled,float(intercept-np.asarray(mu,float)@scaled)


def attribution_groups(md):
    groups=[]
    for level,keys in [('mark',['regulatory_mark']),('tissue',['tissue_group']),('mark_tissue',['regulatory_mark','tissue_group'])]:
        for key, frame in md.groupby(keys,sort=True):
            key=key if isinstance(key,tuple) else (key,)
            mark=key[0] if level!='tissue' else ''
            tissue=key[-1] if level!='mark' else ''
            groups.append((level,mark,tissue,frame.candidate_track_index.to_numpy(),
                           len(frame[['biosample_term_name','regulatory_mark']].drop_duplicates())))
    return groups
