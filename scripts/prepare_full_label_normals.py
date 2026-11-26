"""Station 5 CPU orchestration for the pinned, room-atomic production estimator."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import fcntl
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile
from shutil import copytree
from ditr_dgcnn.finetuning_data import (RELEASE_COMMIT, RELEASE_NAME, RELEASE_PATH, RELEASE_SHA, prepare_training_room)
from ditr_dgcnn.splits import validate_split, room_hash
from ditr_dgcnn.protocol import pretraining_sha256

import numpy
import scipy
from ditr_dgcnn.finetuning_data import load_release, read_training_room
from ditr_dgcnn.geometry import GeometryCache, prepare_geometry
from ditr_dgcnn.paired_run_state import write_json
from ditr_dgcnn.surface_normal_finetuning import approved_settings

SETTINGS_SHA = 'd5f06baf73a7ba3a193a965350196ecf12e3562b9323a837b9f675cdfa6eba06'
REVISION = 'a0cc6bd26bd3e85f688ad338f76095baff385b90'
ROOT = Path.home() / 'data/pix2point-training/area5-label100-k32'
ROOMS = ROOT / 'source'
RAW = Path.home() / 'projects/pix2point/data/Stanford3dDataset_v1.2'
OLD_SOURCE = ROOT.parent / 's3dis-area5-label25'
OLD_CACHE = ROOT.parent / 'locked-pca-d5f06baf73a7/geometry'

def load_full_release(bundle=None):
    original = load_release(bundle)
    data = Path(bundle).read_bytes() if bundle else subprocess.check_output(['git', 'show', f'{RELEASE_COMMIT}:{RELEASE_PATH}'])
    if sha256(data).hexdigest() != RELEASE_SHA:
        raise ValueError('Unverified bundle')
    with ZipFile(BytesIO(data)) as archive:
        split = archive.read(f'{RELEASE_NAME}/splits/area5-label100-subset0.json')
    manifest = json.loads(split)
    groups = validate_split(manifest, require_class_names=True)
    rooms, records = groups['labeled_train'], manifest['source_rooms']
    if (manifest['protocol']['test_area'] != 5
            or manifest['protocol']['label_budget'] != {'percent': 100, 'seed': 0}
            or len(rooms) != 204 or set(rooms) != set(groups['train_pool'])
            or any(r.startswith('Area_5/') for r in rooms)
            or {r: records[r] for r in groups['test']} != original.heldout_records
            or any(records[r] != v for r, v in original.train_records.items())
            or pretraining_sha256(manifest) != original.identity['pretraining_sha256']):
        raise ValueError('Full-split manifest differs from approved lineage')
    return replace(original, train_records={r: records[r] for r in rooms},
                   identity={**original.identity, 'split_sha256': sha256(split).hexdigest(),
                             'labeled_room_sha256': room_hash(rooms), 'labeled_rooms': 204})
CACHE = ROOT / 'geometry'


def emit(**event):
    print(json.dumps(event, sort_keys=True), flush=True)


def room_job(room, records, pca):
    started = perf_counter()
    room_source = ROOMS / room
    destination = CACHE / room
    if not room_source.exists():
        if (OLD_SOURCE / room).is_dir():
            copytree(OLD_SOURCE / room, room_source)
        else:
            prepare_training_room(RAW, ROOMS, room, records)
    read_training_room(ROOMS, room, records)
    if not destination.exists() and (OLD_CACHE / room).is_dir():
        copytree(OLD_CACHE / room, destination)
    reused = destination.exists()
    emit(event='room_started', room=room, counted_points=records[room]['num_points'], reuse=reused)
    if not reused:
        prepare_geometry(room_source, destination, room, records, pca)
    metadata = GeometryCache(destination, room_source, room, pca).metadata
    return {**metadata, 'metadata_sha256': sha256((destination/'metadata.json').read_bytes()).hexdigest(),
            'reused': reused, 'seconds': round(perf_counter()-started, 3)}


def main():
    with (ROOT/'cache.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(['git', 'diff', '--quiet', REVISION, '--', 'src/ditr_dgcnn', 'src/aligned_data'], check=True)
        settings = approved_settings(ROOT/'settings.json', SETTINGS_SHA)
        release = load_full_release()
        records = release.train_records
        assert len(records) == 204 and all(not room.startswith('Area_5/') for room in records)
        CUDA_DISABLED = __import__('os').environ.get('CUDA_VISIBLE_DEVICES') == ''
        assert CUDA_DISABLED
        identity = dict(release=release.identity, code_revision=REVISION, settings_sha256=SETTINGS_SHA,
                        numpy=numpy.__version__, scipy=scipy.__version__, area5_access=False)
        identity_path = ROOT/'identity.json'
        if identity_path.exists():
            assert json.loads(identity_path.read_text()) == identity
        else:
            write_json(identity_path, identity)
        for room in CACHE.glob('*/*'):
            if room.is_dir() and not room.name.startswith('.normals-'):
                assert room.relative_to(CACHE).as_posix() in records
        completed = {}
        started = perf_counter()
        workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        emit(event='cache_started', workers=workers, preexisting_rooms=sum((CACHE/room).exists() for room in records),
             rooms=len(records), points=sum(record['num_points'] for record in records.values()), **identity)
        order = sorted(records, key=lambda room: records[room]['num_points'], reverse=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(room_job, room, {room: records[room]}, settings.normal_settings): room for room in order}
            for job in as_completed(jobs):
                room = jobs[job]
                try:
                    row = job.result()
                except Exception as error:
                    emit(event='room_failed', room=room, error=repr(error))
                    raise
                completed[room] = row
                emit(event='room_verified', room=room, finished=len(completed), valid=row['valid_points'],
                     count=row['num_points'], reused=row['reused'], seconds=row['seconds'])
        reasons = Counter()
        for row in completed.values():
            reasons.update(row['reason_counts'])
        room_metadata = {room: row['metadata_sha256'] for room, row in sorted(completed.items())}
        artifacts = {room: row['artifact_sha256'] for room, row in completed.items()}
        geometry_digest = sha256(json.dumps(artifacts, sort_keys=True).encode()).hexdigest()
        result = dict(**identity, status='verified', geometry_rooms=len(completed),
                      points=sum(row['num_points'] for row in completed.values()),
                      valid_points=sum(row['valid_points'] for row in completed.values()), reasons=dict(reasons),
                      geometry_sha256=geometry_digest, room_metadata_sha256=room_metadata,
                      reused_rooms=sum(row['reused'] for row in completed.values()),
                      seconds=round(perf_counter()-started, 3))
        write_json(ROOT/'cache-receipt.json', result)
        emit(event='cache_verified', **{key:value for key,value in result.items() if key!='room_metadata_sha256'})


if __name__ == '__main__':
    main()
