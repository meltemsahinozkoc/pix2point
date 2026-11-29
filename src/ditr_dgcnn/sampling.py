"""Preserve Meltem's sampled point IDs while avoiding repeated whole-room scans."""
import numpy as np
from ._vendor.data.s3dis import random_indices


class RoomIndex:
    def __init__(self,room,block):
        self.block=float(block)
        self.minimum=np.asarray(room.xyz.min(0))
        self.maximum=np.asarray(room.xyz[:, :2].max(0))
        cells=np.floor((room.xyz[:, :2]-self.minimum[:2])/self.block).astype(np.int64)
        self.ny=int(cells[:,1].max())+1
        code=cells[:,0]*self.ny+cells[:,1]
        order=np.argsort(code,kind='stable')
        values,starts,counts=np.unique(code[order],return_index=True,return_counts=True)
        self.order=order.astype(np.int32)
        self.cells={int(v):(int(s),int(s+c)) for v,s,c in zip(values,starts,counts)}
        self.nx=int(cells[:,0].max())+1

    def block_ids(self,xyz,center):
        half=self.block/2
        # Include adjacent grid cells at floating-point boundaries, then apply
        # exactly the original inclusion predicate and original point ordering.
        lo=np.floor((center-half-self.minimum[:2])/self.block).astype(np.int64)-1
        hi=np.floor((center+half-self.minimum[:2])/self.block).astype(np.int64)+1
        parts=[]
        for x in range(max(0,int(lo[0])),min(self.nx-1,int(hi[0]))+1):
            for y in range(max(0,int(lo[1])),min(self.ny-1,int(hi[1]))+1):
                bounds=self.cells.get(x*self.ny+y)
                if bounds is not None:parts.append(self.order[bounds[0]:bounds[1]])
        candidates=np.concatenate(parts).astype(np.int64)
        selected=candidates[(np.abs(xyz[candidates,:2]-center)<=half).all(1)]
        return np.sort(selected)


def voxel_indices(xyz,voxel):
    keys=np.floor((xyz-xyz.min(0))/voxel).astype(np.int64)
    shape=keys.max(0)+1
    # Integer packing is one-to-one; retain the first original row in each
    # occupied voxel, exactly as np.unique(keys,axis=0,return_index=True).
    volume=int(shape[0])*int(shape[1])*int(shape[2])
    if volume<=np.iinfo(np.int64).max:
        packed=(keys[:,0]*shape[1]+keys[:,1])*shape[2]+keys[:,2]
        _,first=np.unique(packed,return_index=True)
    else:
        _,first=np.unique(keys,axis=0,return_index=True)
    return np.sort(first)


def make_sample(room,n=1024,block=1.5,voxel=.02,seed=0):
    index=getattr(room,'_exact_sampling_index',None)
    if index is None or index.block!=block:
        index=RoomIndex(room,block);room._exact_sampling_index=index
    rng=np.random.default_rng(seed)
    center=room.xyz[rng.integers(len(room)),:2]
    mn,mx=index.minimum[:2],index.maximum
    lo,hi=mn+block/2,mx-block/2
    center=np.where(hi>=lo,np.clip(center,lo,hi),(mn+mx)/2)
    inblock=index.block_ids(room.xyz,center)
    keep=inblock[voxel_indices(room.xyz[inblock],voxel)] if voxel else inblock
    selected=keep[random_indices(len(keep),n,seed)]
    origin=np.array([*center,index.minimum[2]])
    features=np.hstack([room.xyz[selected]-origin,room.rgb[selected]/255.]).astype(np.float32)
    info=dict(centre_xy=center,origin=origin,n_block=len(inblock),n_after_voxel=len(keep),
              with_replacement=len(keep)<n,indices=selected)
    return features,room.labels[selected],info
