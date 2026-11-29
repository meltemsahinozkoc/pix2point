"""Own both large-room locks; finish them sequentially with bounded selection."""
import fcntl
import json
from pathlib import Path
import time
from kt_prepare_geometry import ROOT
from kt_prepare_variants import _one_room_locked
from kt_prepare_geometry import LOG

rooms=('Area_2/auditorium_1','Area_2/auditorium_2')
locks=[]
for room in rooms:
    path=ROOT/'variant-locks'/(room.replace('/','_')+'.lock');path.parent.mkdir(exist_ok=True)
    stream=path.open('a');fcntl.flock(stream,fcntl.LOCK_EX);locks.append(stream)
print(json.dumps(dict(stage='large-rooms-reserved',rooms=rooms)),flush=True)
while not (LOG/'streaming-full-room-PASS.json').exists():time.sleep(15)
for room in rooms:
    base=ROOT/'teacher/baseline'/room
    while not (base/'verification.json').exists():time.sleep(15)
    m=json.loads((base/'metadata.json').read_text())
    row=dict(room_id=room,root=str(base),room_cache=str(ROOT/'room_arrays'/room),
             num_points=m['num_points'],num_views=m['num_views'],status='VERIFIED',
             source_metadata_sha256=m['source_metadata_sha256'])
    print(json.dumps(dict(stage='large-room-start',room_id=room)),flush=True)
    _one_room_locked(row)
    print(json.dumps(dict(stage='large-room-complete',room_id=room)),flush=True)
print('LARGE_ROOMS_COMPLETE',flush=True)
