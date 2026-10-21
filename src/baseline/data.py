"""Room splits, NAS caches and deterministic all-point evaluation blocks."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import hashlib
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from data import s3dis
from baseline.common import DATA_ROOT, nas_path, sha256, write_json

TRAIN_AREAS = ["Area_1", "Area_2", "Area_3", "Area_4", "Area_6"]
ALL_AREAS = [f"Area_{i}" for i in range(1, 7)]


def readiness(root: Path = DATA_ROOT) -> dict:
    root = nas_path(root)
    rows = s3dis.inventory(root) if root.is_dir() else []
    areas = sorted({r["area"] for r in rows if r["annotated"]})
    invalid_rooms = []
    if root.is_dir():
        # Inherited discovery requires a whole-room TXT. Do not silently omit
        # room directories that violate the expected dataset layout.
        for area in ALL_AREAS:
            if (root / area).is_dir():
                invalid_rooms.extend(f"{area}/{p.name}" for p in (root / area).iterdir()
                                     if p.is_dir() and not (p / f"{p.name}.txt").is_file())
    marker = (root / "SYNTHETIC_SMOKE.json").is_file()
    return {
        "kind": "SYNTHETIC_SMOKE" if marker else "REAL_DATA_INVENTORY",
        "data_root": str(root), "geometry_ready": areas == ALL_AREAS and
        bool(rows) and all(r["annotated"] for r in rows) and not invalid_rooms,
        "areas": areas, "rooms": rows, "invalid_room_directories": invalid_rooms,
        "geometry_scope": "XYZ + point RGB + 13-class annotation labels",
        "registered_2d_correspondence_ready": False,
        "registered_2d_note": "S3DIS annotation TXT alone does not provide registered RGB views, camera intrinsics/extrinsics or depth. Stanford 2D-3D-S assets and an explicit alignment check are a separate prerequisite for distillation.",
    }


def make_manifest(rows: list[dict], seed: int, val_fraction: float) -> dict:
    """Fixed room holdout per training Area; nested budgets share one order."""
    train, val = [], []
    for area in TRAIN_AREAS:
        rooms = sorted(f"{area}/{r['room']}" for r in rows if r["area"] == area and r["annotated"])
        if len(rooms) < 2:
            raise ValueError(f"{area}: need at least two annotated rooms for a room holdout")
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(area[-1])]))
        order = [rooms[i] for i in rng.permutation(len(rooms))]
        nval = min(len(rooms) - 1, max(1, math.ceil(len(rooms) * val_fraction)))
        val.extend(order[:nval])
        train.extend(order[nval:])
    rng = np.random.default_rng(seed)
    train = [train[i] for i in rng.permutation(len(train))]
    test = sorted(f"Area_5/{r['room']}" for r in rows if r["area"] == "Area_5" and r["annotated"])
    if not test:
        raise ValueError("No Area_5 rooms found")
    return {"schema_version": 1, "split_seed": seed, "val_fraction": val_fraction,
            "train_pool": train, "val": sorted(val), "test": test,
            "label_subsets": {"0.25": train[:max(1, math.ceil(len(train) * .25))], "1.0": train},
            "point_index_definition": "Zero-based row in sorted annotation-file concatenation, NOT whole-room TXT row order",
            "evaluation_policy": "XY tiles, deterministic spatial chunks, every annotation point counted once; padding masked; absent union excluded from mIoU"}


def manifest_path(config: dict) -> Path:
    fraction = str(config["val_fraction"]).replace(".", "p")
    return nas_path(config["cache_root"]) / f"split-seed{config['split_seed']}-val{fraction}.json"


def _source_metadata(root: Path, room_id: str) -> dict:
    files, ignored = s3dis.object_files(root / room_id)
    if ignored:
        raise ValueError(f"{room_id}: unexpected annotation files {ignored}; review explicitly")
    return {"room_id": room_id, "source_root": str(root),
            "annotation_files": [{"path": str(p.relative_to(root)), "sha256": sha256(p)} for p in files]}


def cache_room(root: Path, cache: Path, room_id: str) -> None:
    """One strict TXT parse per room; arrays mmap during training/evaluation."""
    root, cache = nas_path(root), nas_path(cache)
    target = cache / "rooms" / room_id
    source = _source_metadata(root, room_id)
    if target.exists():
        old = json.loads((target / "metadata.json").read_text())
        if old["source"] != source:
            raise ValueError(f"{room_id}: source changed; use a fresh cache_root")
        for name, expected in old["cache_sha256"].items():
            if sha256(target / name) != expected:
                raise ValueError(f"{room_id}: corrupt cache {name}; use a fresh cache_root")
        return
    area, room = room_id.split("/")
    loaded = s3dis.load_room(root, area, room)
    if len(loaded) == 0:
        raise ValueError(f"Empty room {room_id}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{room}-", dir=target.parent))
    try:
        for name in ("xyz", "rgb", "labels", "instance"):
            np.save(staging / f"{name}.npy", getattr(loaded, name), allow_pickle=False)
        counts = np.bincount(loaded.instance, minlength=len(loaded.objects))
        offsets = np.r_[0, np.cumsum(counts)]
        metadata = {"source": source, "num_points": len(loaded), "objects": loaded.objects,
                    "annotation_offsets": offsets.tolist(), "remapped": loaded.remapped,
                    "point_index_definition": "[annotation_offsets[i], annotation_offsets[i+1]) maps to objects[i].txt; local row = raw_point_index - annotation_offsets[i]",
                    "cache_sha256": {p.name: sha256(p) for p in staging.glob("*.npy")}}
        write_json(staging / "metadata.json", metadata)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def prepare(config: dict, include_test: bool = False) -> Path:
    root, cache = nas_path(config["data_root"]), nas_path(config["cache_root"])
    report = readiness(root)
    if not report["geometry_ready"]:
        raise ValueError(f"S3DIS geometry not ready: {json.dumps(report)}")
    if (report["kind"] == "SYNTHETIC_SMOKE") != (config["kind"] == "SYNTHETIC_SMOKE"):
        raise ValueError("Config kind and dataset synthetic marker disagree")
    manifest = make_manifest(report["rooms"], config["split_seed"], config["val_fraction"])
    manifest.update({"data_root": str(root), "kind": config["kind"], "class_names": s3dis.CLASSES})
    cache.mkdir(parents=True, exist_ok=True)
    path = manifest_path(config)
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Manifest changed: use a new cache_root: {path}")
    rooms = manifest["train_pool"] + manifest["val"] + (manifest["test"] if include_test else [])
    for i, room_id in enumerate(rooms, 1):
        print(f"cache {i}/{len(rooms)} {room_id}", flush=True)
        cache_room(root, cache, room_id)
    if not path.exists():
        write_json(path, manifest)
    return path


class CachedRooms:
    """Bounded mmap LRU: room text is never parsed during optimization."""

    def __init__(self, root: Path, capacity: int = 2):
        self.root = nas_path(root)
        self.capacity = capacity
        self.rooms: OrderedDict[str, s3dis.Room] = OrderedDict()

    def get(self, room_id: str) -> s3dis.Room:
        if room_id in self.rooms:
            self.rooms.move_to_end(room_id)
            return self.rooms[room_id]
        directory = self.root / "rooms" / room_id
        metadata = json.loads((directory / "metadata.json").read_text())
        arrays = [np.load(directory / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                  for key in ("xyz", "rgb", "labels", "instance")]
        area, name = room_id.split("/")
        room = s3dis.Room(area, name, *arrays, metadata["objects"], metadata["remapped"])
        self.rooms[room_id] = room
        if len(self.rooms) > self.capacity:
            self.rooms.popitem(last=False)
        return room


def rgb_noise_for_room(room_id: str, num_points: int, noise_seed: int) -> np.ndarray:
    """One reproducible unit Gaussian per raw point/channel, independent of chunks/models."""
    digest = hashlib.sha256(f"{noise_seed}|{room_id}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed).standard_normal((num_points, 3), dtype=np.float32)


def evaluation_blocks(room: s3dis.Room, n: int, block: float, rgb_noise_std: float = 0.,
                      noise_seed: int = 0):
    """Yield features, labels, raw_indices, valid_mask; each raw row counts once.

    Non-overlapping XY tiles use a fixed room/tile-seeded permutation before
    chunking, so a block samples the tile rather than a thin coordinate strip. A final short
    chunk repeats its own rows for model context only: those repeats have a
    false mask. No voxel thinning, random crop or point subsampling in eval.
    """
    if len(room) == 0 or n < 1 or block <= 0:
        raise ValueError("Nonempty room, positive num_points and block required")
    noise = rgb_noise_for_room(f"{room.area}/{room.room}", len(room), noise_seed) if rgb_noise_std else None
    mn = room.xyz.min(0)
    keys = np.floor((room.xyz[:, :2] - mn[:2]) / block).astype(np.int64)
    order = np.lexsort((np.arange(len(room)), room.xyz[:, 2], room.xyz[:, 1], room.xyz[:, 0], keys[:, 1], keys[:, 0]))
    boundaries = np.flatnonzero(np.any(keys[order][1:] != keys[order][:-1], axis=1)) + 1
    for tile in np.split(order, boundaries):
        tile_xy = keys[tile[0]]
        identity = f"eval-chunks-v1|{room.area}/{room.room}|{tile_xy[0]},{tile_xy[1]}"
        shuffle_seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little")
        tile = np.random.default_rng(shuffle_seed).permutation(tile)
        center = mn[:2] + (tile_xy + .5) * block
        origin = np.array([*center, mn[2]])
        for start in range(0, len(tile), n):
            real = tile[start:start + n]
            indices = np.resize(real, n)
            mask = np.arange(n) < len(real)
            feats = np.hstack([room.xyz[indices] - origin, room.rgb[indices] / 255.]).astype(np.float32)
            if noise is not None:
                feats[:, 3:] = np.clip(feats[:, 3:] + rgb_noise_std * noise[indices], 0., 1.)
            yield feats, room.labels[indices], indices, mask


def synthetic_fixture(root: Path) -> None:
    """Create a tiny marked fixture only on NAS; refuse to overwrite anything."""
    root = nas_path(root)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "SYNTHETIC_SMOKE.json", {"warning": "SYNTHETIC_SMOKE: NOT S3DIS baseline results"})
    rng = np.random.default_rng(11)
    for area in ALL_AREAS:
        for number in range(3):
            room = root / area / f"office_{number + 1}"
            ann = room / "Annotations"
            ann.mkdir(parents=True)
            parts = []
            for class_name in ("chair", "floor", "wall"):
                rows = np.hstack([rng.uniform([0, 0, 0], [2, 2, 3], (23, 3)),
                                  rng.integers(0, 256, (23, 3))])
                np.savetxt(ann / f"{class_name}_1.txt", rows, fmt="%.6f")
                parts.append(rows)
            np.savetxt(room / f"{room.name}.txt", np.vstack(parts)[::-1], fmt="%.6f")
