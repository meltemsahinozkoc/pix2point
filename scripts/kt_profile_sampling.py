"""Separate full-room sampling scans from dense target gathers on a CPU host."""
import cProfile
import io
import json
from pathlib import Path
import pstats
import time
import numpy as np
from ditr_dgcnn._vendor.data.s3dis import Room,make_sample

ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9')
for room_id in ('Area_1/office_1','Area_2/auditorium_2'):
    source=ROOT/'room_arrays'/room_id
    arrays={k:np.load(source/(k+'.npy'),mmap_mode='r') for k in ('xyz','rgb','labels','instance')}
    area,name=room_id.split('/');room=Room(area,name,**arrays)
    targets=np.load(ROOT/'teacher/baseline'/room_id/'teacher_features.npy',mmap_mode='r')
    profile=cProfile.Profile();samples=16;gather=0;start=time.perf_counter()
    profile.enable()
    for seed in range(samples):
        features,labels,info=make_sample(room,n=4096,block=1.5,voxel=.02,seed=seed)
        tick=time.perf_counter();selected=np.asarray(targets[info['indices']],dtype=np.float32)
        assert np.isfinite(selected).all();gather+=time.perf_counter()-tick
    profile.disable();elapsed=time.perf_counter()-start
    output=io.StringIO();pstats.Stats(profile,stream=output).sort_stats('tottime').print_stats(12)
    print(json.dumps(dict(room=room_id,num_points=len(room),samples=samples,seconds=elapsed,
        seconds_per_sample=elapsed/samples,gather_seconds=gather)),flush=True)
    print(output.getvalue(),flush=True)
