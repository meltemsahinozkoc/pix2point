"""Build all five teacher policies on KT_CPU after the shared cache is sealed."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import copy
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

from aligned_data.config import sha256, write_json
from patch_alignment.targets import METHODS, policy_for
from patch_alignment.fast_targets import build_variant, room_context
from kt_prepare_geometry import ROOT, LOG


def one_room(row):
    lock=ROOT/'variant-locks'/(row['room_id'].replace('/','_')+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        return _one_room_locked(row)


def _one_room_locked(row):
    result={}
    with room_context(row['root'],row['room_cache']):
        for method in METHODS:
            destination=ROOT/'teacher'/method/row['room_id']
            meta=build_variant(row['root'],destination,row['room_cache'],method)
            out=copy.deepcopy(row)
            out.update(root=str(destination),valid_points=meta['valid_points'],coverage=meta['coverage'],
                metadata_sha256=sha256(destination/'metadata.json'),
                verification_sha256=sha256(destination/'verification.json'))
            result[method]=out
            print(json.dumps(dict(stage='variant-room',method=method,room_id=row['room_id'])),flush=True)
    return row['room_id'],result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--num-shards',type=int,default=1)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--memory-budget-gb',type=int,default=128)
    parser.add_argument('--adopt-rooms')
    args=parser.parse_args()
    if not 0<=args.shard_index<args.num_shards or args.workers<1:
        parser.error('Invalid shard or worker count')
    try:
        base_path=ROOT/'teacher/baseline/index.json'
        inventory_path=LOG/'geometry-inventory.json'
        while not inventory_path.exists(): time.sleep(15)
        inventory=json.loads(inventory_path.read_text())
        all_rooms={room for room,views in inventory['room_views'].items() if views>0}
        expected={room for room in all_rooms
            if int(hashlib.sha256(room.encode()).hexdigest(),16)%args.num_shards==args.shard_index}
        completed={}
        submitted=set()
        for room in expected:
            base=ROOT/'teacher/baseline'/room/'metadata.json'
            if not base.exists():continue
            base_hash=sha256(base)
            reusable=True
            for method in METHODS:
                root=ROOT/'teacher'/method/room
                if not (root/'verification.json').exists():reusable=False;break
                meta=json.loads((root/'metadata.json').read_text())
                proof=json.loads((root/'verification.json').read_text())
                if (proof.get('status')!='PASS' or proof.get('metadata_sha256')!=sha256(root/'metadata.json')
                        or meta.get('base_metadata_sha256')!=base_hash
                        or meta.get('patch_alignment')!=policy_for(method)):
                    reusable=False;break
            if reusable:completed[room]=True;submitted.add(room)
        print(json.dumps(dict(stage='resume-verified-rooms',count=len(completed),total=len(expected))),flush=True)
        adopted=set(json.loads(Path(args.adopt_rooms).read_text())['rooms']) if args.adopt_rooms else set()
        adopted&=expected-set(completed)
        submitted.update(adopted)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            active=set()
            allocations={}
            while len(completed)<len(expected):
                for room in list(adopted):
                    if all((ROOT/'teacher'/method/room/'verification.json').is_file() for method in METHODS):
                        completed[room]=True;adopted.remove(room)
                        print(json.dumps(dict(stage='adopted-verified-room',room_id=room,
                            completed=len(completed),total=len(expected))),flush=True)
                for room in sorted(expected-submitted):
                    if len(active)>=args.workers: break
                    root=ROOT/'teacher/baseline'/room
                    proof=root/'verification.json'
                    if not proof.exists(): continue
                    meta=json.loads((root/'metadata.json').read_text())
                    if json.loads(proof.read_text()).get('status')!='PASS':
                        raise ValueError(f'Shared cache verification failed: {room}')
                    geometry=json.loads((root/'geometry.json').read_text())
                    observations=sum(row['visible_points'] for row in geometry['views'])
                    estimate=meta['num_points']*384*4*3+observations*64+256*2**20
                    if active and sum(allocations.values())+estimate>args.memory_budget_gb*2**30:
                        continue
                    if estimate>args.memory_budget_gb*2**30:
                        raise ValueError(f'Room exceeds configured CPU memory budget: {room}')
                    row=dict(room_id=room,root=str(root),room_cache=str(ROOT/'room_arrays'/room),
                        num_points=meta['num_points'],num_views=meta['num_views'],status='VERIFIED',
                        source_metadata_sha256=meta['source_metadata_sha256'])
                    future=pool.submit(one_room,row)
                    active.add(future);allocations[future]=estimate;submitted.add(room)
                if not active:
                    time.sleep(15);continue
                done,active=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                for future in done:
                    allocations.pop(future)
                    room,result=future.result();completed[room]=result
                    print(json.dumps(dict(stage='all-variants-room-complete',room_id=room,
                        completed=len(completed),total=len(expected))),flush=True)
        write_json(LOG/f'variants-shard{args.shard_index}-complete.json',
            dict(status='COMPLETE',num_rooms=len(expected),num_shards=args.num_shards))
        if args.shard_index!=0:return
        while not base_path.exists() or any(not (LOG/f'variants-shard{i}-complete.json').exists()
                                           for i in range(args.num_shards)):
            for path in LOG.glob('variants-shard*-error.json'):
                raise RuntimeError(path.read_text())
            time.sleep(15)
        base=json.loads(base_path.read_text())
        if base.get('complete') is not True: raise ValueError('Shared index is incomplete')
        for method in METHODS:
            index=copy.deepcopy(base)
            index['rooms']=[]
            for row in base['rooms']:
                out=copy.deepcopy(row)
                if row['status']=='VERIFIED':
                    root=ROOT/'teacher'/method/row['room_id']
                    meta=json.loads((root/'metadata.json').read_text())
                    out.update(root=str(root),valid_points=meta['valid_points'],coverage=meta['coverage'],
                        metadata_sha256=sha256(root/'metadata.json'),
                        verification_sha256=sha256(root/'verification.json'))
                index['rooms'].append(out)
            index['summary']['valid_points']=sum(row['valid_points'] for row in index['rooms'])
            destination=ROOT/'teacher'/method/'index.json'
            if destination.exists():
                if json.loads(destination.read_text())!=index:
                    raise ValueError(f'Existing method index differs: {destination}')
            else:write_json(destination,index)
        write_json(LOG/'variants-complete.json',dict(status='COMPLETE',methods=list(METHODS),num_rooms=len(all_rooms)))
    except BaseException as error:
        error_state=dict(error=repr(error),traceback=traceback.format_exc())
        write_json(LOG/f'variants-shard{args.shard_index}-error.json',error_state)
        write_json(LOG/'variants-error.json',error_state)
        raise


if __name__=='__main__':main()
