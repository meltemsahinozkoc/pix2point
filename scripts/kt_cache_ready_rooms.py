"""GPU feature queue sharing unchanged main geometry/cache verification contracts."""
import json
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing
import os
from pathlib import Path
import time

from aligned_data.batch import _verified_report
from aligned_data.config import write_json
from aligned_data.full import cache_all
from aligned_data.pipeline import build_features
from aligned_data.teacher import setup_teacher
from kt_prepare_geometry import DB, ROOT, RAW, REGISTERED, LOG, room_config


def one_room(room):
    import torch
    torch.cuda.set_per_process_memory_fraction(.025,device=0)
    print(json.dumps(dict(stage='features-room-start',room_id=room)),flush=True)
    config=room_config(room)
    build_features(config)
    _verified_report(Path(config['output_root']),Path(config['room_cache']))
    return room


def main():
    setup_teacher(DB)
    while not (LOG/'geometry-inventory.json').exists():
        if (LOG/'geometry-error.json').exists():
            raise RuntimeError((LOG/'geometry-error.json').read_text())
        time.sleep(15)
    inventory = json.loads((LOG/'geometry-inventory.json').read_text())
    pending={room for room,count in inventory['room_views'].items() if count>0}
    completed=0
    for room in list(pending):
        proof=ROOT/'teacher/baseline'/room/'verification.json'
        if proof.exists() and json.loads(proof.read_text()).get('status')=='PASS':
            pending.remove(room);completed+=1
    adopted=set()
    if os.environ.get('KT_CACHE_ADOPT'):
        adopted=set(json.loads(Path(os.environ['KT_CACHE_ADOPT']).read_text())['rooms'])&pending
        pending-=adopted
    workers=int(os.environ.get('KT_CACHE_WORKERS','8'))
    # Multiple small frozen teachers overlap CPU aggregation and GPU extraction.
    # Limit both concurrent processes and dense CPU accumulator memory.
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        active={}
        while pending or active or adopted:
            if (LOG/'geometry-error.json').exists():
                raise RuntimeError((LOG/'geometry-error.json').read_text())
            for room in list(adopted):
                proof=ROOT/'teacher/baseline'/room/'verification.json'
                if proof.exists():
                    adopted.remove(room);completed+=1
                    print(json.dumps(dict(stage='adopted-verified-room',room_id=room,completed=completed)),flush=True)
            reserved=0
            for room in adopted:
                metadata=json.loads((ROOT/'room_arrays'/room/'metadata.json').read_text())
                reserved+=metadata['num_points']*384*4*2+2**30
            for room in sorted(pending):
                if len(active)>=workers:break
                if not (ROOT/'teacher/baseline'/room/'geometry.json').is_file():continue
                meta=json.loads((ROOT/'room_arrays'/room/'metadata.json').read_text())
                estimate=meta['num_points']*384*4*2+2**30
                if (active or adopted) and reserved+sum(active.values())+estimate>72*2**30:continue
                if estimate>72*2**30:raise ValueError(f'Room exceeds CPU cache budget: {room}')
                active[pool.submit(one_room,room)]=estimate;pending.remove(room)
            if not active:
                time.sleep(15);continue
            done,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
            for future in done:
                room=future.result();active.pop(future);completed+=1
                print(json.dumps(dict(stage='features-room-complete',room_id=room,
                    completed=completed,total=inventory['num_rooms'])),flush=True)
    while not (LOG/'geometry-complete.json').is_file():
        if (LOG/'geometry-error.json').exists():
            raise RuntimeError((LOG/'geometry-error.json').read_text())
        time.sleep(15)
    index = cache_all(RAW, REGISTERED, ROOT/'room_arrays', ROOT/'teacher/baseline', DB/'torch_hub')
    write_json(LOG/'cache-complete.json', index['summary'])
    print(json.dumps(dict(stage='full-cache-complete', **index['summary'])), flush=True)


if __name__ == '__main__':
    main()
