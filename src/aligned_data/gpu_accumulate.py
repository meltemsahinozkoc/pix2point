"""Resume cached image maps and accumulate the last large room on GPU."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from .config import object_sha256,sha256,validate_config,write_json
from .pipeline import (inputs,_saved_geometry,_validate_match,_signature,_write_dense_targets,
                       load_teacher,teacher_metadata,extract_map,sample_features,CLASSES)


def build_features_gpu(config):
    config=validate_config(config)
    xyz,images,source,room_meta=inputs(config)
    output=Path(config['output_root'])
    geometry=_saved_geometry(config,xyz,images,source)
    geometry_hash=sha256(output/'geometry.json')
    if (output/'metadata.json').exists():
        from .pipeline import _reuse_feature_cache
        return _reuse_feature_cache(config,output,geometry_hash)
    maps=output/'feature_maps';maps.mkdir(exist_ok=True)
    started=time.monotonic();n=len(xyz);channels=config['feature_dim']
    budget=max(2*2**30,n*channels*4+3*2**30)
    total=torch.cuda.get_device_properties(0).total_memory
    free,_=torch.cuda.mem_get_info()
    if free<budget:raise RuntimeError(f'GPU accumulation needs {budget/2**30:.1f} GiB; free {free/2**30:.1f}')
    torch.cuda.set_per_process_memory_fraction(min(budget/total,.30),device=0)
    sums=torch.zeros((n,channels),dtype=torch.float32,device='cuda:0')
    counts=np.zeros(n,np.uint16)
    model=load_teacher(config);teacher=teacher_metadata(model,config)
    views=[]
    for row in geometry['views']:
        with np.load(output/row['geometry'],allow_pickle=False) as match:
            ids,uv=_validate_match(match,row,n)
        path=maps/f"{row['view_id']:05d}.npy"
        reused=path.exists()
        if reused:
            array=np.load(path,allow_pickle=False)
            grid=config['image_size']//config['patch_size']
            if array.shape!=(channels,grid,grid) or array.dtype!=np.float32 or not np.isfinite(array).all():
                raise ValueError(f'Invalid saved map: {path}')
            feature_map=torch.from_numpy(array).unsqueeze(0).to('cuda:0')
            wh=tuple(row['original_wh'])
        else:
            feature_map,wh=extract_map(model,row['rgb'],config)
            np.save(path,feature_map[0].float().cpu().numpy(),allow_pickle=False)
        if list(wh)!=row['original_wh']:raise ValueError('Image dimensions changed')
        for offset in range(0,len(ids),config['chunk_points']):
            sl=slice(offset,offset+config['chunk_points'])
            index=torch.as_tensor(ids[sl].astype(np.int64),device='cuda:0')
            values=sample_features(feature_map,uv[sl],wh)
            # IDs are unique within each view. One ordered float32 add per point.
            sums.index_add_(0,index,values)
        counts[ids]+=1
        views.append(dict(row,feature_map=str(path.relative_to(output)),feature_map_sha256=sha256(path)))
        print(json.dumps(dict(stage='gpu-dense-features',room_id=config['room_id'],view=row['view_id']+1,
            total=len(images),reused_map=reused,elapsed=time.monotonic()-started)),flush=True)
    cpu_sums=sums.cpu().numpy();del sums
    valid=_write_dense_targets(output,cpu_sums,counts,config['chunk_points']);del cpu_sums
    write_json(output/'views.json',views)
    labels=np.load(Path(config['room_cache'])/'labels.npy',mmap_mode='r')
    coverage=[dict(class_name=name,total=int((labels==i).sum()),valid=int(valid[labels==i].sum()))
        for i,name in enumerate(room_meta.get('class_names',CLASSES))]
    meta=dict(schema_version=1,status='BUILT_UNVERIFIED',room_id=config['room_id'],num_points=n,
        feature_dim=channels,num_views=len(images),valid_points=int(valid.sum()),coverage=float(valid.mean()),
        per_class_coverage=coverage,config=config,config_sha256=object_sha256(config),
        stage_signature=_signature(config,features=True),geometry_manifest_sha256=geometry_hash,teacher=teacher,
        artifact_sha256={name:sha256(output/name) for name in
            ('teacher_features.npy','point_ids.npy','view_counts.npy','valid_mask.npy')},
        views_sha256=sha256(output/'views.json'),seconds=time.monotonic()-started,**source)
    write_json(output/'metadata.json',meta)
    return meta
