"""Upgrade CPU orchestrators to shared room locking while draining active rooms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument('--parent',type=int,required=True)
parser.add_argument('--shard',type=int,required=True)
parser.add_argument('--workers',type=int,required=True)
args=parser.parse_args()
REPO=Path('/home/work/minki/pix2point_full_s3dis')
ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9')
old=Path(f'/proc/{args.parent}')
command=(old/'cmdline').read_bytes().decode().replace('\0',' ')
if 'kt_prepare_variants.py' not in command:raise RuntimeError('Unexpected old orchestrator identity')
children=list(map(int,(old/'task'/str(args.parent)/'children').read_text().split()))
os.kill(args.parent,signal.SIGSTOP)
time.sleep(3)
methods=('random','consistency','bilinear','patch_reliability','joint')
rooms=set()
for method in methods:
    base=ROOT/'teacher'/method
    rooms.update(p.relative_to(base).as_posix() for p in base.glob('Area_*/*') if p.is_dir())
claimed={room for room in rooms if int(hashlib.sha256(room.encode()).hexdigest(),16)%2==args.shard
         and not all((ROOT/'teacher'/m/room/'verification.json').exists() for m in methods)}
for pid in children:
    try:fds=list(Path(f'/proc/{pid}/fd').iterdir())
    except FileNotFoundError:continue
    for fd in fds:
        try:target=Path(os.readlink(fd))
        except OSError:continue
        for base in (ROOT/'teacher/baseline',ROOT/'room_arrays'):
            if target.is_relative_to(base):
                parts=target.relative_to(base).parts
                if len(parts)>=3:
                    room='/'.join(parts[:2])
                    if not all((ROOT/'teacher'/m/room/'verification.json').exists() for m in methods):
                        claimed.add(room)
claim=REPO/'logs'/f'adopt-variants-gpu-shard{args.shard}.json'
claim.write_text(json.dumps(dict(rooms=sorted(claimed)))+'\n')
argv=[sys.executable,'-u',str(REPO/'scripts/kt_prepare_variants.py'),'--shard-index',str(args.shard),
      '--num-shards','2','--workers',str(args.workers),'--memory-budget-gb','64','--adopt-rooms',str(claim)]
replacement=subprocess.Popen(argv)
(REPO/'logs'/f'gpu-assist-ready-shard{args.shard}.json').write_text(json.dumps(dict(
    pid=replacement.pid,old_parent=args.parent,old_children=children,claimed=sorted(claimed)))+'\n')
print(json.dumps(dict(stage='locking-workers-ready',pid=replacement.pid,adopted_rooms=sorted(claimed))),flush=True)
while True:
    complete=all(all((ROOT/'teacher'/m/room/'verification.json').exists() for m in methods) for room in claimed)
    states=[]
    for pid in children:
        try:states.append(Path(f'/proc/{pid}/stat').read_text().split()[2])
        except FileNotFoundError:pass
    if complete and all(state in ('S','Z') for state in states):break
    time.sleep(10)
for pid in children:
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
os.kill(args.parent,signal.SIGTERM);os.kill(args.parent,signal.SIGCONT)
print('PREVIOUS_CPU_WORK_DRAINED_WITHOUT_RECOMPUTATION',flush=True)
raise SystemExit(replacement.wait())
