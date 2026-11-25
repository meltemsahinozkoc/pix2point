"""Verify the published encoder lineage and prepare only the released training rooms."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from aligned_data.rooms import prepare_room
from .cache import sha256 as file_sha256
from .geometry import GeometryCache, prepare_geometry
from .protocol import pretraining_sha256
from .splits import CLASS_NAMES, room_hash, validate_split
from ._vendor.data.s3dis import Room, make_sample


ROOT = Path(__file__).resolve().parents[2]
RELEASE_COMMIT = 'ebd052babce0b84ed0e787dbcd7179ebb1518499'
RELEASE_NAME = 's3dis-area5-distilled-v1'
RELEASE_PATH = f'checkpoints/{RELEASE_NAME}/{RELEASE_NAME}.zip'
RELEASE_SHA = '9188e99264410c2e2da01959607ff1767f779daef7e105d260a5e11b837fea39'
ENCODER_SHA = '9bc79a8dc90688d83dafd45af9d4b7fe4bdc3f1717afc068354fc9e64c4633ab'
RUNTIME_REVISION = 'f66d1dadb82e97ded7750567a043e4783305b01c'
SOURCE_ARRAYS = ('xyz.npy', 'rgb.npy', 'labels.npy', 'instance.npy')
GEOMETRY_FILES = ('metadata.json', 'normals.npy', 'valid.npy', 'reason.npy', 'point_ids.npy')


@dataclass(frozen=True)
class Release:
    encoder: bytes
    train_records: dict
    identity: dict
    heldout_records: dict


def load_release(bundle=None):
    data = (Path(bundle).read_bytes() if bundle is not None else subprocess.check_output(
        ['git', 'show', f'{RELEASE_COMMIT}:{RELEASE_PATH}'], cwd=ROOT))
    if sha256(data).hexdigest() != RELEASE_SHA:
        raise ValueError('Shared release ZIP differs from the pinned artifact')
    with ZipFile(BytesIO(data)) as archive:
        encoder = archive.read(f'{RELEASE_NAME}/distill/model/encoder_last.pth')
        settings = json.loads(archive.read(f'{RELEASE_NAME}/distill/pipeline-settings.json'))
        split_bytes = archive.read(f'{RELEASE_NAME}/splits/area5-label25-subset0.json')
    if sha256(encoder).hexdigest() != ENCODER_SHA:
        raise ValueError('Released encoder digest differs')
    manifest = json.loads(split_bytes)
    groups = validate_split(manifest, require_class_names=True)
    rooms = groups['labeled_train']
    heldout = groups['test']
    if (manifest['protocol']['test_area'] != 5 or manifest['protocol']['label_budget'] != {'percent': 25, 'seed': 0}
            or len(rooms) != 51 or len(groups['train_pool']) != 204 or len(heldout) != 68
            or set(groups['val']) != set(heldout) or any(room.startswith('Area_5/') for room in rooms)):
        raise ValueError('Shared release no longer identifies the agreed 51-room Area 5 holdout')
    if (settings['stage'] != 'distill' or settings['official_revision'] != RUNTIME_REVISION
            or settings['settings']['epochs'] != 100 or len(groups['distill_train']) != 199
            or settings['teacher_index_sha256'] != manifest['protocol']['teacher_index_sha256']
            or settings['pretraining_sha256'] != pretraining_sha256(manifest)):
        raise ValueError('Shared encoder lineage differs from the published distillation run')
    identity = dict(commit=RELEASE_COMMIT, bundle_sha256=RELEASE_SHA, encoder_sha256=ENCODER_SHA,
                    split_sha256=sha256(split_bytes).hexdigest(), labeled_room_sha256=room_hash(rooms),
                    labeled_rooms=len(rooms), heldout_rooms=len(heldout), distill_rooms=199,
                    pretraining_sha256=settings['pretraining_sha256'])
    records = manifest['source_rooms']
    return Release(encoder, {room: records[room] for room in rooms}, identity,
                   {room: records[room] for room in heldout})


def training_path(root, room_id, records):
    if room_id not in records or room_id.startswith('Area_5/'):
        raise ValueError(f'Room is outside the released labeled training set: {room_id}')
    path = root / room_id
    if path != path.resolve():
        raise ValueError(f'Training room path must be local to its root: {room_id}')
    return path


def local_file(path):
    if path != path.resolve() or not path.is_file():
        raise ValueError(f'Expected a local regular file: {path}')
    return path


def prepare_training_room(raw_root, output_root, room_id, records):
    annotations = training_path(raw_root, room_id, records) / 'Annotations'
    if annotations != annotations.resolve() or any(p.is_symlink() for p in annotations.iterdir()):
        raise ValueError(f'Annotation paths must stay inside the training room: {room_id}')
    output = training_path(output_root, room_id, records)
    prepare_room(raw_root, room_id, output, allow_known_repairs=True)
    metadata_path = output / 'metadata.json'
    metadata = json.loads(metadata_path.read_bytes())
    expected = records[room_id]
    # The published XYZ/RGB may use a different NumPy storage order for identical rows.
    for name in ('xyz.npy', 'rgb.npy'):
        path = output / name
        if file_sha256(path) != expected['cache_sha256'][name]:
            array = np.load(path, allow_pickle=False)
            convert = np.asfortranarray if array.flags.c_contiguous else np.ascontiguousarray
            np.save(path, convert(array), allow_pickle=False)
            metadata['cache_sha256'][name] = file_sha256(path)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    read_training_room(output_root, room_id, records)
    return metadata


def read_training_room(root, room_id, records):
    return _read_verified_room(training_path(root, room_id, records), room_id, records)


def read_heldout_room(root, room_id, records):
    if room_id not in records or not room_id.startswith('Area_5/'):
        raise ValueError('Only the sealed held-out room roster can be scored')
    directory = root / room_id
    if directory != directory.resolve():
        raise ValueError('Held-out room must be local to its stated root')
    return _read_verified_room(directory, room_id, records)


def _read_verified_room(directory, room_id, records):
    meta = json.loads(local_file(directory / 'metadata.json').read_bytes())
    expected = records[room_id]
    n = expected['num_points']
    if (meta['source']['room_id'] != room_id or meta['num_points'] != n or meta['class_names'] != CLASS_NAMES
            or meta['cache_sha256'] != expected['cache_sha256']):
        raise ValueError(f'Room metadata differs from the released identity: {room_id}')
    arrays = []
    shapes = ((n, 3), (n, 3), (n,), (n,))
    dtypes = (np.float64, np.uint8, np.int64, np.int32)
    for filename, shape, dtype in zip(SOURCE_ARRAYS, shapes, dtypes):
        path = local_file(directory / filename)
        if file_sha256(path) != expected['cache_sha256'][filename]:
            raise ValueError(f'Released source digest differs: {room_id}/{filename}')
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f'Released source array layout differs: {room_id}/{filename}')
        arrays.append(array)
    if not np.isfinite(arrays[0]).all() or np.any((arrays[2] < 0) | (arrays[2] >= len(CLASS_NAMES))):
        raise ValueError(f'Nonfinite coordinates or invalid semantic class IDs: {room_id}')
    return Room(*room_id.split('/'), *arrays)


def build_geometry(source, output, records, settings):
    for room_id in records:
        read_training_room(source, room_id, records)
        prepare_geometry(training_path(source, room_id, records), training_path(output, room_id, records),
                         room_id, records, settings)


class TrainingBlocks:
    """Verified training-only arrays; normal targets follow the sampler's original row IDs."""

    def __init__(self, source, geometry, records, settings):
        self.settings = settings
        self.rooms = {room: read_training_room(source, room, records) for room in records}
        self.targets = {}
        for room in self.rooms:
            target = training_path(geometry, room, records)
            for filename in GEOMETRY_FILES:
                local_file(target / filename)
            self.targets[room] = GeometryCache(target, training_path(source, room, records), room,
                                               settings.normal_settings)

    def sample(self, room, epoch, index):
        s = self.settings
        seed = int(np.random.SeedSequence([s.seed, epoch, index]).generate_state(1)[0])
        features, labels, info = make_sample(self.rooms[room], n=s.points_per_block,
                                             block=s.block_size_m, voxel=s.voxel_size_m, seed=seed)
        ids = np.asarray(info['indices'], dtype=np.int64)
        return features, labels, ids, self.targets[room].gather(ids)
