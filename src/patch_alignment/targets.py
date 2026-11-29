"""Reaggregate the shared full-data teacher maps using the five existing policies.

No image teacher, projection, student, optimizer, or split changes occur here.
Legacy patch coordinates and per-token/per-view normalization are explicit in
the policy receipt, distinct from main's raw bilinear mean-then-normalize cache.
"""
import copy
import json
from pathlib import Path
import time

import numpy as np

from aligned_data.cache import AlignedTeacherCache
from aligned_data.config import object_sha256, sha256, write_json
from .policy import bilinear_support, patch_reliability, view_reliability, selection_mask

EPS = 1e-6
METHODS = ('random', 'consistency', 'bilinear', 'patch_reliability', 'joint')
CHUNK = 16384


def policy_for(method):
    if method not in METHODS:
        raise ValueError(f'Unknown patch alignment method: {method}')
    return dict(version=1, method=method, candidate_views='same_room',
        patch_assignment='bilinear' if method == 'bilinear' else 'direct',
        view_selection=method if method in ('random','consistency') else 'all',
        reliability={'joint':'joint','patch_reliability':'patch'}.get(method,'none'),
        aggregation='weighted' if method in ('joint','patch_reliability') else 'mean',
        max_views=4 if method == 'random' else None, consistency_min_cosine=.5,
        selection_seed=0, pixel_coordinates='legacy uv/WH*grid, no half-pixel shift',
        normalization='unit tokens; bilinear view normalized; weighted mean; final L2',
        epsilon=EPS, implementation_sha256=sha256(__file__),
        policy_helpers_sha256=sha256(Path(__file__).with_name('policy.py')))


def load_records(base):
    rows = json.loads((base/'views.json').read_text())
    records = []
    for row in rows:
        with np.load(base/row['geometry'], allow_pickle=False) as match:
            records.append(dict(row=row, point=np.asarray(match['point_ids']),
                uv=np.asarray(match['uv']), residual=np.asarray(match['depth_error'])))
    return records


def unit_map(base, row):
    values = np.asarray(np.load(base/row['feature_map'], mmap_mode='r'), dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values,axis=0,keepdims=True), EPS)


def observe(base, record, start, stop, *, bilinear=False):
    """Bound temporary feature gathers to CHUNK visible point observations."""
    row = record['row']
    values = record['_units'] if '_units' in record else unit_map(base, row)
    grid = values.shape[1]
    uv = record['uv'][start:stop]
    col, rr = (uv.astype(np.float64) / row['original_wh'] * grid).T
    if not bilinear:
        r = np.clip(np.floor(rr).astype(np.int64),0,grid-1)
        c = np.clip(np.floor(col).astype(np.int64),0,grid-1)
        features = values[:,r,c].T.copy()
    else:
        r0,c0,r1,c1,w00,w01,w10,w11 = bilinear_support(rr,col,grid)
        features = (values[:,r0,c0].T*w00[:,None] + values[:,r0,c1].T*w01[:,None]
                    + values[:,r1,c0].T*w10[:,None] + values[:,r1,c1].T*w11[:,None]).astype(np.float32)
        features /= np.maximum(np.linalg.norm(features,axis=1,keepdims=True),EPS)
    return features, rr, col


def selected_masks(base, records, n, policy):
    mode = policy['view_selection']
    if mode == 'all':
        return [np.ones(len(record['point']),dtype=bool) for record in records]
    point = np.concatenate([r['point'] for r in records])
    view = np.concatenate([np.full(len(r['point']),r['row']['view_id'],np.int32) for r in records])
    cosine = None
    if mode == 'consistency':
        total = np.zeros((n,384),np.float32)
        for record in records:
            record['_units'] = unit_map(base,record['row'])
            for start in range(0,len(record['point']),CHUNK):
                stop=start+CHUNK; features,_,_=observe(base,record,start,stop)
                total[record['point'][start:stop]] += features
            del record['_units']
        norms=np.linalg.norm(total,axis=1)
        # Normalize sums: same direction as normalizing the mean of unit views.
        # The legacy epsilon applies to mean norm, so account for view counts.
        counts=np.bincount(point,minlength=n)
        defined=norms > EPS*np.maximum(counts,1)
        total /= np.maximum(norms[:,None],EPS)
        parts=[]
        for record in records:
            record['_units']=unit_map(base,record['row'])
            scores=np.empty(len(record['point']),np.float32)
            for start in range(0,len(scores),CHUNK):
                ids=record['point'][start:start+CHUNK]
                features,_,_=observe(base,record,start,start+CHUNK)
                scores[start:start+CHUNK]=np.where(defined[ids],np.sum(features*total[ids],axis=1),0)
            parts.append(scores);del record['_units']
        cosine=np.concatenate(parts)
        del total
    mask=selection_mask(point,view,cosine,policy)
    ends=np.cumsum([len(r['point']) for r in records])
    return np.split(mask,ends[:-1])


def aggregate(base, records, n, policy, *, only_ids=None):
    """Use CPU RAM for dense accumulators; the student never holds these matrices."""
    masks=selected_masks(base,records,n,policy)
    size=n if only_ids is None else len(only_ids)
    sums=np.zeros((size,384),np.float32)
    counts=np.zeros(size,np.uint16)
    weights=np.zeros(size,np.float32)
    for record,mask in zip(records,masks):
        record['_units']=unit_map(base,record['row'])
        for start in range(0,len(record['point']),CHUNK):
            stop=start+CHUNK
            ids=record['point'][start:stop]
            chosen=mask[start:stop].copy()
            if only_ids is not None:
                positions=np.searchsorted(only_ids,ids)
                hit=positions<len(only_ids)
                hit[hit] &= only_ids[positions[hit]] == ids[hit]
                chosen &= hit
            if not chosen.any(): continue
            features,rr,col=observe(base,record,start,stop,bilinear=policy['patch_assignment']=='bilinear')
            ww=np.ones(len(ids),np.float64)
            if policy['reliability'] != 'none':
                ww *= patch_reliability(rr,col,record['_units'].shape[1])
            if policy['reliability']=='joint':
                ww *= view_reliability(record['residual'][start:stop],record['tolerance'])
            chosen &= ww>0
            index=ids[chosen] if only_ids is None else positions[chosen]
            sums[index] += features[chosen]*ww[chosen,None].astype(np.float32)
            weights[index] += ww[chosen].astype(np.float32)
            counts[index] += 1
        del record['_units']
    sums /= np.maximum(weights[:,None],np.finfo(np.float32).tiny)
    norms=np.linalg.norm(sums,axis=1)
    valid=(weights>0)&(norms>EPS)
    counts[~valid]=0
    sums /= np.maximum(norms[:,None],EPS)
    sums[~valid]=0
    return sums,counts,valid


def build_variant(base, destination, source_room, method):
    base,destination,source_room=map(Path,(base,destination,source_room))
    policy=policy_for(method)
    if (destination/'metadata.json').exists():
        cache=AlignedTeacherCache(destination,room_cache=source_room)
        cache.validate_artifacts()
        if (cache.metadata.get('patch_alignment') != policy
                or cache.metadata.get('base_metadata_sha256') != sha256(base/'metadata.json')):
            raise ValueError('Existing variant identity differs')
        report=json.loads((destination/'verification.json').read_text())
        if report.get('status')!='PASS' or report.get('metadata_sha256')!=sha256(destination/'metadata.json'):
            raise ValueError('Existing variant verification differs')
        return cache.metadata
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Incomplete variant preserved: {destination}')
    baseline=AlignedTeacherCache(base,room_cache=source_room)
    baseline.validate_artifacts()
    proof=json.loads((base/'verification.json').read_text())
    if proof.get('status')!='PASS' or proof.get('metadata_sha256')!=sha256(base/'metadata.json'):
        raise ValueError('Variant requires a verified shared teacher cache')
    records=load_records(base)
    for record in records:
        record['tolerance']=baseline.metadata['config']['depth_tolerance_m']
        for kind in ('geometry','feature_map'):
            if sha256(base/record['row'][kind])!=record['row'][kind+'_sha256']:
                raise ValueError(f'Shared {kind} changed')
    destination.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    features,counts,valid=aggregate(base,records,baseline.num_points,policy)
    for name,array in (('teacher_features',features.astype(np.float16)),
                       ('point_ids',np.arange(baseline.num_points,dtype=np.int32)),
                       ('valid_mask',valid),('view_counts',counts)):
        np.save(destination/(name+'.npy'),array,allow_pickle=False)
    # Read-back and repeated aggregation on sampled original rows. Cross-kernel
    # independence is checked separately against the reviewed torch reference.
    selected=np.sort(np.random.default_rng(0).choice(baseline.num_points,min(128,baseline.num_points),replace=False))
    expected,expected_counts,expected_valid=aggregate(base,records,baseline.num_points,policy,only_ids=selected)
    actual=np.asarray(np.load(destination/'teacher_features.npy',mmap_mode='r')[selected],np.float32)
    error=float(np.max(np.abs(expected-actual))) if len(selected) else 0.
    if (error>=.001 or not np.array_equal(expected_counts,counts[selected])
            or not np.array_equal(expected_valid,valid[selected])):
        raise ValueError('Variant sampled target/count verification failed')
    meta=copy.deepcopy(baseline.metadata)
    meta.update(patch_alignment=policy,base_metadata_sha256=sha256(base/'metadata.json'),
        base_cache_root=str(base.resolve()),generator='patch_alignment.targets.build_variant',
        valid_points=int(valid.sum()),coverage=float(valid.mean()),
        seconds=time.monotonic()-started,stage_signature=object_sha256(policy),
        artifact_sha256={name:sha256(destination/name) for name in
            ('teacher_features.npy','point_ids.npy','valid_mask.npy','view_counts.npy')})
    # A distinct portable policy prevents mixing targets or reusing another encoder.
    meta['config']['output_root']=str(destination.resolve())
    meta['config']['aggregation']='patch-alignment:'+json.dumps(policy,sort_keys=True)
    meta['teacher']['pixel_to_feature']=policy['pixel_coordinates']+'; '+policy['normalization']
    meta['config_sha256']=object_sha256(meta['config'])
    labels=np.load(source_room/'labels.npy',mmap_mode='r')
    for i,row in enumerate(meta.get('per_class_coverage',[])):
        row['valid']=int(valid[labels==i].sum())
    write_json(destination/'metadata.json',meta)
    AlignedTeacherCache(destination,room_cache=source_room).validate_artifacts()
    write_json(destination/'verification.json',dict(status='PASS',room_id=meta['room_id'],
        num_points=baseline.num_points,num_views=meta['num_views'],valid_points=int(valid.sum()),
        coverage=float(valid.mean()),counts_match=True,independent_points=len(selected),
        independent_max_error=error,metadata_sha256=sha256(destination/'metadata.json'),
        verification='repeat aggregation on sampled original rows; full artifact/source hashes'))
    return meta
