"""Equivalent view selection without a room-wide observation sort/copy."""
import numpy as np
from . import targets as ref


def selected_masks(base, records, n, policy):
    mode=policy['view_selection']
    if mode=='all':return [np.ones(len(r['point']),bool) for r in records]
    counts=np.zeros(n,np.int32)
    for r in records:counts[r['point']]+=1
    if mode=='random':
        limit=int(policy['max_views']);ranks=np.full((n,limit),-1,np.int32)
        rng=np.random.default_rng(int(policy['selection_seed']))
        for point in np.flatnonzero(counts>limit):
            ranks[point]=np.sort(rng.choice(int(counts[point]),size=limit,replace=False))
        seen=np.zeros(n,np.int32);masks=[]
        for r in records:
            ids=r['point'];mask=np.empty(len(ids),bool)
            for start in range(0,len(ids),ref.CHUNK):
                ii=ids[start:start+ref.CHUNK]
                mask[start:start+ref.CHUNK]=(counts[ii]<=limit)|np.any(ranks[ii]==seen[ii,None],axis=1)
            masks.append(mask);seen[ids]+=1
        return masks
    if mode!='consistency' or policy['max_views'] is not None:
        raise ValueError('Unsupported streaming selection policy')
    total=np.zeros((n,384),np.float32)
    for r in records:
        r['_units']=ref.unit_map(base,r['row'])
        for start in range(0,len(r['point']),ref.CHUNK):
            f,_,_=ref.observe(base,r,start,start+ref.CHUNK)
            total[r['point'][start:start+ref.CHUNK]]+=f
        r.pop('_units',None)
    defined=np.zeros(n,bool)
    for start in range(0,n,ref.CHUNK):
        stop=start+ref.CHUNK;block=total[start:stop]
        norms=np.linalg.norm(block,axis=1)
        defined[start:stop]=norms>ref.EPS*np.maximum(counts[start:stop],1)
        block/=np.maximum(norms[:,None],ref.EPS)
    best=np.full(n,-np.inf,np.float32);best_view=np.full(n,np.iinfo(np.int32).max,np.int32)
    passed=np.zeros(n,bool);masks=[]
    for r in records:
        r['_units']=ref.unit_map(base,r['row']);ids=r['point'];vid=r['row']['view_id']
        mask=np.empty(len(ids),bool)
        for start in range(0,len(ids),ref.CHUNK):
            ii=ids[start:start+ref.CHUNK];f,_,_=ref.observe(base,r,start,start+ref.CHUNK)
            scores=np.where(defined[ii],np.sum(f*total[ii],axis=1),0)
            hit=scores>=float(policy['consistency_min_cosine'])
            mask[start:start+ref.CHUNK]=hit;passed[ii]|=hit
            better=(scores>best[ii])|((scores==best[ii])&(vid<best_view[ii]))
            best[ii[better]]=scores[better];best_view[ii[better]]=vid
        masks.append(mask);r.pop('_units',None)
    del total
    for r,mask in zip(records,masks):
        for start in range(0,len(mask),ref.CHUNK):
            ii=r['point'][start:start+ref.CHUNK]
            mask[start:start+ref.CHUNK]|=(~passed[ii])&(best_view[ii]==r['row']['view_id'])
    return masks
