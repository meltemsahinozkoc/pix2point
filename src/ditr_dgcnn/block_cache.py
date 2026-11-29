"""Precomputed training blocks looked up by (room, sample seed).

make_sample(room, n, block, voxel, seed) is a pure function of the room arrays and the
seed, so its result can be computed ahead of training. A cache row stores the selected
original row ids and the block origin; features and labels are rebuilt from the room the
dataset already holds, giving byte-identical outputs. A key that is not cached (or a
different n/block/voxel) falls back to make_sample, so training never depends on the
cache being complete. Enable with PIX2POINT_BLOCK_CACHE=dir1[:dir2...].
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import data as _data
from . import sampling as _sampling
from .splits import S3DIS_ROOMS

ROOM_NUMBER = {room: i for i, room in enumerate(sorted(S3DIS_ROOMS))}
_STATE = dict(caches=[], hits=0, misses=0, checked=0, check_rate=0.0, original=None)


def key_of(room_id, seed):
    return np.uint64((ROOM_NUMBER[room_id] << 32) | (int(seed) & 0xFFFFFFFF))


class BlockCache:
    def __init__(self, root):
        root = Path(root)
        self.meta = json.loads((root / "meta.json").read_text())
        self.keys = np.load(root / "keys.npy")
        self.done = np.load(root / "done.npy", mmap_mode="r")
        self.indices = np.load(root / "indices.npy", mmap_mode="r")
        self.origins = np.load(root / "origins.npy", mmap_mode="r")
        self.params = (int(self.meta["npoints"]), float(self.meta["block"]), float(self.meta["voxel"]))

    def lookup(self, key, params):
        if params != self.params:
            return None
        pos = int(np.searchsorted(self.keys, key))
        if pos >= len(self.keys) or self.keys[pos] != key or not self.done[pos]:
            return None
        return np.asarray(self.indices[pos], dtype=np.int64), np.asarray(self.origins[pos])


def cached_make_sample(room, n=1024, block=1.5, voxel=.02, seed=0):
    room_id = getattr(room, "_cache_room_id", None)
    hit = None
    if room_id is not None:
        key = key_of(room_id, seed)
        params = (int(n), float(block), float(voxel))
        for cache in _STATE["caches"]:
            hit = cache.lookup(key, params)
            if hit is not None:
                break
    if hit is None:
        _STATE["misses"] += 1
        return _STATE["original"](room, n=n, block=block, voxel=voxel, seed=seed)
    _STATE["hits"] += 1
    selected, origin = hit
    origin = origin.astype(room.xyz.dtype)
    features = np.hstack([room.xyz[selected] - origin, room.rgb[selected] / 255.]).astype(np.float32)
    info = dict(origin=origin, indices=selected, block_cache=True)
    result = (features, room.labels[selected], info)
    if _STATE["check_rate"] and np.random.default_rng([int(seed) & 0xFFFFFFFF, 7]).random() < _STATE["check_rate"]:
        ref = _STATE["original"](room, n=n, block=block, voxel=voxel, seed=seed)
        if not (np.array_equal(ref[0], features) and np.array_equal(ref[1], result[1])
                and np.array_equal(np.asarray(ref[2]["indices"]), selected)):
            raise RuntimeError(f"Block cache differs from make_sample: {room_id} seed {seed}")
        _STATE["checked"] += 1
    total = _STATE["hits"] + _STATE["misses"]
    if total % 20000 == 0:
        print(json.dumps(dict(block_cache_pid=os.getpid(), hits=_STATE["hits"], misses=_STATE["misses"],
                              checked=_STATE["checked"])), file=sys.stderr, flush=True)
    return result


def install(dirs, check_rate=0.001):
    if _STATE["original"] is not None:
        return
    _STATE["caches"] = [BlockCache(d) for d in dirs if d and (Path(d) / "meta.json").is_file() and (Path(d) / "done.npy").is_file()]
    _STATE["check_rate"] = float(check_rate)
    _STATE["original"] = _sampling.make_sample
    original_get_room = _data._RoomDataset._get_room

    def tagged_get_room(self, room_id):
        room = original_get_room(self, room_id)
        room._cache_room_id = room_id
        return room

    _data._RoomDataset._get_room = tagged_get_room
    _data.make_sample = cached_make_sample
    print(json.dumps(dict(block_cache="installed", dirs=dirs, rows=[len(c.keys) for c in _STATE["caches"]],
                          check_rate=check_rate)), file=sys.stderr, flush=True)


def install_from_env():
    value = os.environ.get("PIX2POINT_BLOCK_CACHE")
    if value:
        install(value.split(":"), float(os.environ.get("PIX2POINT_BLOCK_CACHE_CHECK", "0.001")))
