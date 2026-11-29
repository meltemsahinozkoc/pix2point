"""Compare identical dense target reads through NFS and verified local storage."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from ditr_dgcnn._vendor.data.s3dis import Room
from ditr_dgcnn.sampling import make_sample

root=Path('/home/work/minki/pix2point_data/full-main61549c9');room_id='Area_1/office_1'
base=root/'teacher/baseline'/room_id;source=base/'teacher_features.npy'
local=Path('/home/work/pix2point_local_cache_61549c9')/'baseline'/room_id/source.name
local.parent.mkdir(parents=True,exist_ok=True)
expected=json.loads((base/'metadata.json').read_text())['artifact_sha256'][source.name]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
start=time.perf_counter()
if not local.exists():
    temporary=local.with_suffix('.copying');shutil.copyfile(source,temporary)
    if digest(temporary)!=expected:raise ValueError('Local target copy SHA256 mismatch')
    temporary.rename(local)
assert digest(local)==expected
copy_seconds=time.perf_counter()-start
folder=root/'room_arrays'/room_id
arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('xyz','rgb','labels','instance')}
room=Room('Area_1','office_1',**arrays)
ids=[make_sample(room,n=4096,seed=i)[2]['indices'] for i in range(32)]
result=dict(copy_seconds=copy_seconds,bytes=source.stat().st_size,source_sha256=expected)
reference=[]
for name,path in [('nfs',source),('local',local)]:
    values=np.load(path,mmap_mode='r');start=time.perf_counter()
    for i,index in enumerate(ids):
        out=np.asarray(values[index],np.float32)
        if name=='nfs':reference.append(out)
        else:np.testing.assert_array_equal(out,reference[i])
    result[name+'_seconds']=time.perf_counter()-start
result['identical']=True
Path(__file__).resolve().parents[1].joinpath('logs/local-target-read-profile.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
