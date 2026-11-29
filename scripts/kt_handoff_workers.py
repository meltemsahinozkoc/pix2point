"""Drain paused orchestration safely before replacing worker implementation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO=Path('/home/work/minki/pix2point_full_s3dis')
ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9/teacher')
parser=argparse.ArgumentParser()
parser.add_argument('--parent',type=int,required=True)
parser.add_argument('--children',required=True)
parser.add_argument('--kind',choices=['variants','cache'],required=True)
parser.add_argument('--shard',type=int,default=0)
parser.add_argument('--workers',type=int,default=8)
args=parser.parse_args()
children=list(map(int,args.children.split(',')))


def process(pid):
    path=Path(f'/proc/{pid}/stat')
    if not path.exists():return None
    fields=path.read_text().split()
    return dict(state=fields[2],parent=int(fields[3]),ticks=int(fields[13])+int(fields[14]))


def unfinished():
    if args.kind=='cache':
        return [str(p.parent) for p in (ROOT/'baseline').glob('Area_*/*/FEATURES_STARTED.json')
                if not (p.parent/'verification.json').exists()]
    rooms={p.relative_to(ROOT/method).as_posix() for method in
           ('random','consistency','bilinear','patch_reliability','joint')
           for p in (ROOT/method).glob('Area_*/*') if p.is_dir()}
    return [room for room in rooms if int(hashlib.sha256(room.encode()).hexdigest(),16)%2==args.shard
            and not all((ROOT/method/room/'verification.json').exists() for method in
                        ('random','consistency','bilinear','patch_reliability','joint'))]


parent=process(args.parent)
if parent is None or parent['state'] not in ('T','t'):
    raise RuntimeError('Old orchestrator must be paused before safe handoff')
claimed=unfinished()
claim_file=REPO/'logs'/f'adopt-{args.kind}-{args.shard}.json'
claim_file.write_text(json.dumps(dict(rooms=claimed))+'\n')
if args.kind=='variants':
    argv=[sys.executable,'-u',str(REPO/'scripts/kt_prepare_variants.py'),
          '--shard-index',str(args.shard),'--num-shards','2','--workers',str(args.workers),
          '--memory-budget-gb','128','--adopt-rooms',str(claim_file)]
    replacement=subprocess.Popen(argv)
else:
    # Use a distinct session while the old guarded shell drains its current rooms.
    os.environ['KT_CACHE_ADOPT']=str(claim_file)
    os.environ['KT_CACHE_WORKERS']=str(args.workers)
    replacement=subprocess.Popen(['bash',str(REPO/'scripts/kt_full_queue.sh'),'cache'])
print(json.dumps(dict(stage='optimized-workers-started',pid=replacement.pid,adopted_rooms=claimed)),flush=True)
previous=None;stable=0
while True:
    statuses={pid:process(pid) for pid in children}
    if any(row and row['parent']!=args.parent for row in statuses.values()):
        raise RuntimeError('Child identity changed; refused termination')
    ticks={pid:row['ticks'] if row else None for pid,row in statuses.items()}
    idle=all(row is None or row['state'] in ('S','Z') for row in statuses.values())
    pending=unfinished()
    stable=stable+1 if idle and not pending and ticks==previous else 0
    if stable>=2:break
    print(json.dumps(dict(stage='draining-old-workers',unfinished=len(pending),idle=idle)),flush=True)
    previous=ticks;time.sleep(5)
for pid in children:
    if process(pid):os.kill(pid,signal.SIGTERM)
os.kill(args.parent,signal.SIGTERM)
os.kill(args.parent,signal.SIGCONT)
print('OLD_WORKERS_DRAINED_OUTPUTS_PRESERVED',flush=True)
raise SystemExit(replacement.wait())
