"""Equivalent aggregation with shared immutable inputs and sparse verification.

The original policy identity remains in targets.py. Numerical operations within
each point/view keep their order; completed original caches remain reusable.
"""
from collections import OrderedDict
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

from . import targets as reference
from .streaming_selection import selected_masks

_sha256=reference.sha256
_cache_type=reference.AlignedTeacherCache
_load_records=reference.load_records
_unit_map=reference.unit_map
_aggregate=reference.aggregate
_context=None


def _fingerprint(path):
    stat=Path(path).stat()
    return stat.st_size,stat.st_mtime_ns,stat.st_ino


class RoomContext:
    def __init__(self,base,source):
        self.base=Path(base).resolve();self.source=Path(source).resolve()
        self.cache=_cache_type(self.base,room_cache=self.source)
        self.norm_error=self.cache.validate_artifacts()
        self.records=_load_records(self.base)
        self.hashes={};self.units=OrderedDict();self.unit_bytes=0
        self.source_fingerprints={p:_fingerprint(p) for p in
            [self.source/name for name in ('metadata.json','xyz.npy','rgb.npy','labels.npy','instance.npy')]}
        self.base_fingerprints={p:_fingerprint(p) for p in
            [self.base/name for name in ('metadata.json','verification.json','teacher_features.npy',
                                        'point_ids.npy','valid_mask.npy','view_counts.npy')]}
        self.cache.validate_artifacts=self.validated_baseline

    def check_inputs(self):
        if any(_fingerprint(p)!=value for p,value in
               list(self.source_fingerprints.items())+list(self.base_fingerprints.items())):
            raise ValueError('Verified immutable room inputs changed during aggregation')

    def validated_baseline(self):
        self.check_inputs()
        return self.norm_error

    def cache_factory(self,root,room_cache=None):
        self.check_inputs()
        if Path(root).resolve()==self.base:return self.cache
        # Source bytes were verified once, with unchanged file fingerprints;
        # every generated target still receives full array/hash/norm validation.
        return _cache_type(root,room_cache=None)

    def digest(self,path):
        path=Path(path).resolve();stamp=_fingerprint(path)
        if path in self.hashes:
            previous,value=self.hashes[path]
            if previous!=stamp:raise ValueError(f'Input changed after verification: {path}')
            return value
        value=_sha256(path)
        if stamp!=_fingerprint(path):raise ValueError(f'Input changed while hashing: {path}')
        self.hashes[path]=(stamp,value)
        return value

    def unit_map(self,base,row):
        path=Path(base)/row['feature_map']
        if path in self.units:
            value,stamp=self.units.pop(path)
            if _fingerprint(path)!=stamp:raise ValueError('Feature map changed')
            self.units[path]=(value,stamp)
            return value
        value=_unit_map(base,row)
        # Cache all maps for ordinary rooms; bound large-room retention to 2 GiB.
        while self.units and self.unit_bytes+value.nbytes>2*2**30:
            _,(old,_)=self.units.popitem(last=False);self.unit_bytes-=old.nbytes
        self.units[path]=(value,_fingerprint(path));self.unit_bytes+=value.nbytes
        return value


@contextmanager
def room_context(base,source):
    global _context
    if _context is not None:
        if _context.base!=Path(base).resolve() or _context.source!=Path(source).resolve():
            raise RuntimeError('Nested different room context')
        yield _context;return
    ctx=RoomContext(base,source)
    _context=ctx
    reference.AlignedTeacherCache=ctx.cache_factory
    reference.sha256=ctx.digest
    reference.load_records=lambda base:ctx.records
    reference.unit_map=ctx.unit_map
    reference.aggregate=aggregate
    try:
        yield ctx
        ctx.check_inputs()
    finally:
        reference.AlignedTeacherCache=_cache_type
        reference.sha256=_sha256
        reference.load_records=_load_records
        reference.unit_map=_unit_map
        reference.aggregate=_aggregate
        del ctx.cache.validate_artifacts
        ctx.units.clear();ctx.records.clear();ctx.hashes.clear()
        _context=None


def _subset(records,selected):
    rows=[]
    for record in records:
        positions=np.searchsorted(selected,record['point'])
        hit=positions<len(selected)
        hit[hit]&=selected[positions[hit]]==record['point'][hit]
        rows.append(dict(record,point=positions[hit].astype(np.int32),uv=record['uv'][hit],
                         residual=record['residual'][hit]))
    return rows


def aggregate(base,records,n,policy,*,only_ids=None):
    if only_ids is not None and policy['view_selection']!='random':
        # Every selection/mean is independent per point. Compress sample rows
        # before consistency selection, avoiding a second full-room feature mean.
        records=_subset(records,only_ids);n=len(only_ids);only_ids=None
    masks=selected_masks(base,records,n,policy)
    size=n if only_ids is None else len(only_ids)
    sums=np.zeros((size,384),np.float32)
    counts=np.zeros(size,np.uint16);weights=np.zeros(size,np.float32)
    for record,mask in zip(records,masks):
        for start in range(0,len(record['point']),reference.CHUNK):
            stop=start+reference.CHUNK
            ids=record['point'][start:stop]
            chosen=mask[start:stop].copy()
            if only_ids is not None:
                positions=np.searchsorted(only_ids,ids)
                hit=positions<len(only_ids)
                hit[hit]&=only_ids[positions[hit]]==ids[hit]
                chosen&=hit
            if not chosen.any():continue
            if '_units' not in record:
                record['_units']=reference.unit_map(base,record['row'])
            sub=dict(record,point=ids[chosen],uv=record['uv'][start:stop][chosen],
                     residual=record['residual'][start:stop][chosen])
            features,rr,col=reference.observe(base,sub,0,len(sub['point']),
                bilinear=policy['patch_assignment']=='bilinear')
            ww=np.ones(len(rr),np.float64)
            if policy['reliability']!='none':
                ww*=reference.patch_reliability(rr,col,record['_units'].shape[1])
            if policy['reliability']=='joint':
                ww*=reference.view_reliability(sub['residual'],record['tolerance'])
            positive=ww>0
            index=(ids[chosen] if only_ids is None else positions[chosen])[positive]
            sums[index]+=features[positive]*ww[positive,None].astype(np.float32)
            weights[index]+=ww[positive].astype(np.float32);counts[index]+=1
        record.pop('_units',None)
    valid=np.zeros(size,bool)
    for start in range(0,size,reference.CHUNK):
        stop=start+reference.CHUNK
        block=sums[start:stop];ww=weights[start:stop]
        block/=np.maximum(ww[:,None],np.finfo(np.float32).tiny)
        norms=np.linalg.norm(block,axis=1)
        keep=(ww>0)&(norms>reference.EPS)
        valid[start:stop]=keep
        block/=np.maximum(norms[:,None],reference.EPS);block[~keep]=0
    counts[~valid]=0
    return sums,counts,valid


def build_variant(base,destination,source_room,method):
    destination=Path(destination)
    existing=(destination/'metadata.json').exists()
    with room_context(base,source_room) as ctx:
        meta=reference.build_variant(base,destination,source_room,method)
        if not existing:
            meta['execution_optimization']=dict(implementation_sha256=_sha256(__file__),
                source_validation='shared immutable room; full target hashes/norms retained',
                verification='same sampled point selection; feature gathers restricted to selected rows')
            reference.write_json(destination/'metadata.json',meta)
            ctx.hashes.pop((destination/'metadata.json').resolve(),None)
            proof=json.loads((destination/'verification.json').read_text())
            proof['metadata_sha256']=_sha256(destination/'metadata.json')
            reference.write_json(destination/'verification.json',proof)
        return meta
