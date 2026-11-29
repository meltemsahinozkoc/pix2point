"""Finish the final room and publish the unchanged full-cache contract."""
import argparse
import json
import os
from pathlib import Path

from aligned_data.gpu_accumulate import build_features_gpu
from aligned_data.batch import _verified_report
from aligned_data.full import cache_all
from aligned_data.config import write_json
from kt_prepare_geometry import ROOT,RAW,REGISTERED,DB,LOG,room_config

parser=argparse.ArgumentParser()
parser.add_argument('--test',action='store_true')
args=parser.parse_args()
if args.test:
    room='Area_1/hallway_4';base=ROOT/'teacher/baseline'/room
    out=ROOT/'optimization-check/dense-gpu'/room
    out.mkdir(parents=True,exist_ok=True)
    (out/'feature_maps').mkdir(exist_ok=True)
    (out/'geometry').mkdir(exist_ok=True)
    for folder in ('feature_maps','geometry'):
        for source in (base/folder).iterdir():
            target=out/folder/source.name
            if not target.exists():os.link(source,target)
    if not (out/'geometry.json').exists():os.link(base/'geometry.json',out/'geometry.json')
    config=room_config(room);config['output_root']=str(out)
    meta=build_features_gpu(config)
    _verified_report(out,ROOT/'room_arrays'/room)
    expected=json.loads((base/'metadata.json').read_text())['artifact_sha256']
    assert expected==meta['artifact_sha256'],'Dense GPU accumulation changed array bytes'
    print('DENSE_GPU_ALL_FOUR_ARRAY_HASHES_IDENTICAL',flush=True)
else:
    room='Area_2/auditorium_2'
    config=room_config(room)
    build_features_gpu(config)
    _verified_report(Path(config['output_root']),ROOT/'room_arrays'/room)
    result=cache_all(RAW,REGISTERED,ROOT/'room_arrays',ROOT/'teacher/baseline',DB/'torch_hub')
    write_json(LOG/'cache-complete.json',result['summary'])
    print(json.dumps(dict(stage='full-cache-complete',**result['summary'])),flush=True)
