"""GPU-assist CPU workers without duplicating any room's target writes."""
import fcntl
import json
from pathlib import Path
import time

from patch_alignment import gpu_targets
from patch_alignment.fast_targets import room_context
from patch_alignment.targets import METHODS
from kt_prepare_geometry import ROOT,LOG


def main():
    locks=ROOT/'variant-locks';locks.mkdir(parents=True,exist_ok=True)
    old_adopted=set()
    for path in LOG.glob('adopt-variants-*.json'):
        old_adopted.update(json.loads(path.read_text())['rooms'])
    while not (LOG/'variants-complete.json').exists():
        progressed=False
        paths=sorted((ROOT/'teacher/baseline').glob('Area_*/*/verification.json'))
        # Reverse order lets GPU and CPU process different ready rooms first.
        for proof in reversed(paths):
            base=proof.parent;room=base.relative_to(ROOT/'teacher/baseline').as_posix()
            if room in old_adopted:continue
            output=[ROOT/'teacher'/method/room for method in METHODS]
            if all((path/'verification.json').exists() for path in output):continue
            lock=locks/(room.replace('/','_')+'.lock')
            with lock.open('a') as stream:
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                # Existing workers from before locking must finish their room.
                if any(path.exists() and not (path/'verification.json').exists() for path in output):continue
                start=time.monotonic()
                print(json.dumps(dict(stage='gpu-variants-room-start',room_id=room)),flush=True)
                with room_context(base,ROOT/'room_arrays'/room):
                    for method,destination in zip(METHODS,output):
                        if (destination/'verification.json').exists():continue
                        meta=gpu_targets.build_variant(base,destination,ROOT/'room_arrays'/room,method)
                        print(json.dumps(dict(stage='gpu-variant-complete',room_id=room,method=method,
                            valid_points=meta['valid_points'])),flush=True)
                print(json.dumps(dict(stage='gpu-variants-room-complete',room_id=room,
                    seconds=time.monotonic()-start)),flush=True)
                progressed=True
                break
        if not progressed:time.sleep(15)


if __name__=='__main__':main()
