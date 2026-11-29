"""Measure one real-room build without touching production target outputs."""
import argparse
import cProfile
import json
from pathlib import Path
import pstats
import time

ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9')
parser=argparse.ArgumentParser()
parser.add_argument('--fast',action='store_true')
parser.add_argument('--gpu',action='store_true')
parser.add_argument('--room',default='Area_1/office_1')
args=parser.parse_args()
if args.gpu:
    from patch_alignment.gpu_targets import build_variant
elif args.fast:
    from patch_alignment.fast_targets import build_variant
else:
    from patch_alignment.targets import build_variant
base=ROOT/'teacher/baseline'/args.room
source=ROOT/'room_arrays'/args.room
out=ROOT/'optimization-check'/args.room/('gpu' if args.gpu else 'optimized' if args.fast else 'reference')
profile=cProfile.Profile()
start=time.monotonic()
result=profile.runcall(build_variant,base,out,source,'bilinear')
print(json.dumps(dict(seconds=time.monotonic()-start,valid_points=result['valid_points'],
                     artifact_sha256=result['artifact_sha256'])),flush=True)
pstats.Stats(profile).sort_stats('cumtime').print_stats(28)
