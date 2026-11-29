"""Require exact complete real-room artifact equality before enabling selection."""
import json
from kt_prepare_geometry import ROOT,LOG
from patch_alignment.fast_targets import build_variant,room_context

room='Area_1/office_1';results={}
base=ROOT/'teacher/baseline'/room;source=ROOT/'room_arrays'/room
with room_context(base,source):
    for method in ('random','consistency'):
        previous=json.loads((ROOT/'teacher'/method/room/'metadata.json').read_text())
        destination=ROOT/'optimization-check/streaming-selection'/method/room
        result=build_variant(base,destination,source,method)
        expected=previous['artifact_sha256'];actual=result['artifact_sha256']
        if actual!=expected:raise AssertionError(f'Full-room target bytes changed: {method}')
        results[method]=dict(status='EXACT_MATCH',num_points=result['num_points'],
            arrays=actual,seconds=result['seconds'])
        print(json.dumps(dict(stage='streaming-full-room-identical',method=method,**results[method])),flush=True)
(LOG/'streaming-full-room-PASS.json').write_text(json.dumps(results,indent=2)+'\n')
print('STREAMING_REAL_ROOM_ALL_FOUR_ARRAYS_IDENTICAL',flush=True)
