"""Generate future methods in isolated directories while CPU finishes bilinear."""
import fcntl
import json
from pathlib import Path
import time

from aligned_data.config import write_json
from patch_alignment import gpu_targets
from patch_alignment.fast_targets import room_context
from kt_prepare_geometry import ROOT, LOG

ROOM='Area_2/auditorium_2'
STAGING=ROOT/'teacher/.parallel-gpu-aud2'


def main():
    lock=(LOG/'parallel-large-gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=ROOT/'teacher/baseline'/ROOM;source=ROOT/'room_arrays'/ROOM
    print(json.dumps(dict(stage='parallel-large-gpu-initializing',room=ROOM)),flush=True)
    with room_context(base,source):
        for method in ('patch_reliability','joint'):
            if (ROOT/'teacher'/method/ROOM/'verification.json').is_file():continue
            destination=STAGING/method/ROOM
            started=time.monotonic()
            print(json.dumps(dict(stage='parallel-large-gpu-start',method=method,destination=str(destination))),flush=True)
            meta=gpu_targets.build_variant(base,destination,source,method)
            write_json(LOG/f'parallel-large-gpu-{method}-ready.json',dict(
                status='READY',method=method,room=ROOM,root=str(destination),
                valid_points=meta['valid_points'],seconds=time.monotonic()-started))
            print(json.dumps(dict(stage='parallel-large-gpu-ready',method=method,seconds=time.monotonic()-started)),flush=True)
    print('PARALLEL_LARGE_GPU_COMPLETE',flush=True)


if __name__=='__main__':main()
