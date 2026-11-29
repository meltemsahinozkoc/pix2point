"""Verify exact real-room samples and measure sampling-only wall time."""
import json
from pathlib import Path
import time
import numpy as np
from ditr_dgcnn._vendor.data.s3dis import Room,make_sample as original
from ditr_dgcnn.sampling import make_sample

ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9');results={}
for room_id in ('Area_1/office_1','Area_2/auditorium_2'):
    source=ROOT/'room_arrays'/room_id
    arrays={k:np.load(source/(k+'.npy'),mmap_mode='r') for k in ('xyz','rgb','labels','instance')}
    area,name=room_id.split('/');room=Room(area,name,**arrays)
    expected=[];start=time.perf_counter()
    for seed in range(16):expected.append(original(room,n=4096,seed=seed))
    old=time.perf_counter()-start;start=time.perf_counter()
    for seed in range(16):
        actual=make_sample(room,n=4096,seed=seed);a=expected[seed]
        np.testing.assert_array_equal(actual[0],a[0]);np.testing.assert_array_equal(actual[1],a[1])
        for key in actual[2]:np.testing.assert_array_equal(actual[2][key],a[2][key])
    cold=time.perf_counter()-start;start=time.perf_counter()
    for seed in range(16):make_sample(room,n=4096,seed=seed)
    warm=time.perf_counter()-start
    results[room_id]=dict(points=len(room),samples=16,exact_match=True,original_seconds=old,
                         indexed_first_seconds=cold,indexed_warm_seconds=warm,speedup=old/warm)
    print(json.dumps(results[room_id]),flush=True)
    del room,expected
Path(__file__).resolve().parents[1].joinpath('logs/sampling-full-room-PASS.json').write_text(json.dumps(results,indent=2)+'\n')
