"""GPU gathers/interpolation with unchanged CPU coordinate and norm arithmetic."""
from contextlib import contextmanager
from pathlib import Path
import json

import numpy as np
import torch

from . import targets as reference
from . import fast_targets

_map_key=None
_map=None


@torch.inference_mode()
def observe(base,record,start,stop,*,bilinear=False):
    global _map_key,_map
    row=record['row']
    values=record.get('_units')
    if values is None:values=reference.unit_map(base,row)
    key=(str(Path(base).resolve()),row['feature_map'])
    if key!=_map_key:
        _map=torch.from_numpy(np.asarray(values)).to('cuda:0')
        _map_key=key
    grid=values.shape[1]
    uv=record['uv'][start:stop]
    col,rr=(uv.astype(np.float64)/row['original_wh']*grid).T
    if len(rr)==0:return np.empty((0,384),np.float32),rr,col
    if not bilinear:
        r=np.clip(np.floor(rr).astype(np.int64),0,grid-1)
        c=np.clip(np.floor(col).astype(np.int64),0,grid-1)
        rt=torch.as_tensor(r,device='cuda:0');ct=torch.as_tensor(c,device='cuda:0')
        result=_map[:,rt,ct].T.contiguous().cpu().numpy()
    else:
        r0,c0,r1,c1,w00,w01,w10,w11=reference.bilinear_support(rr,col,grid)
        r0,c0,r1,c1=[torch.as_tensor(x,device='cuda:0') for x in (r0,c0,r1,c1)]
        # Float64 and separate eager operations retain the NumPy interpolation
        # order. Unit normalization and final accumulation stay on CPU.
        result=_map[:,r0,c0].T.to(torch.float64)
        result*=torch.as_tensor(w00,device='cuda:0')[:,None]
        for r,c,w in ((r0,c1,w01),(r1,c0,w10),(r1,c1,w11)):
            term=_map[:,r,c].T.to(torch.float64)
            term*=torch.as_tensor(w,device='cuda:0')[:,None]
            result+=term
        result=result.float().contiguous().cpu().numpy()
        result/=np.maximum(np.linalg.norm(result,axis=1,keepdims=True),reference.EPS)
    return result,rr,col


@contextmanager
def gpu_sampling():
    global _map_key,_map
    original=reference.observe
    reference.observe=observe
    try:yield
    finally:
        reference.observe=original
        _map_key=None;_map=None


def aggregate(base,records,n,policy,*,only_ids=None):
    with gpu_sampling():
        return fast_targets.aggregate(base,records,n,policy,only_ids=only_ids)


def build_variant(base,destination,source_room,method):
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,device=0)
    with fast_targets.room_context(base,source_room),gpu_sampling():
        result=fast_targets.build_variant(base,destination,source_room,method)
        result['execution_optimization']['gpu_interpolation_sha256']=fast_targets._sha256(__file__)
        reference.write_json(Path(destination)/'metadata.json',result)
        proof=json.loads((Path(destination)/'verification.json').read_text())
        proof['metadata_sha256']=fast_targets._sha256(Path(destination)/'metadata.json')
        reference.write_json(Path(destination)/'verification.json',proof)
        return result
