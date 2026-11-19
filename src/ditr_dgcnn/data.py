"""Official DITR datasets backed by stable S3DIS rows and dense teacher caches."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from .cache import AlignedTeacherCache, sha256
from .protocol import teacher_policy
from .splits import validate_split
from pointcept.datasets.builder import DATASETS

from ._vendor.data.s3dis import CLASSES, Room, make_sample

_ARRAYS = ("xyz.npy", "rgb.npy", "labels.npy", "instance.npy")


def _path(value, base=None):
    value = os.path.expandvars(os.path.expanduser(str(value)))
    if re.search(r"\$\{?\w+", value):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(value)
    if not path.is_absolute():
        path = Path(base or Path.cwd()) / path
    return path.resolve()


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _checked_rooms(rooms, split_path, split, *, manifest=None):
    raw_manifest = json.loads(_path(split_path).read_text()) if manifest is None else manifest
    manifest = validate_split(raw_manifest)
    groups = {"train": "labeled_train",
              "distill": "distill_train", "val": "val", "test": "test", "diagnostic": "train_pool"}
    if split not in groups:
        raise ValueError("split must be train, distill, val, or test")
    if not isinstance(rooms, (list, tuple)) or not rooms:
        raise ValueError("rooms must explicitly list at least one S3DIS room")
    if any(not isinstance(room, str) or not re.fullmatch(r"Area_[1-6]/[A-Za-z0-9][A-Za-z0-9_-]*", room)
           for room in rooms):
        raise ValueError("Only explicit Area_1..Area_6/room_name IDs are supported")
    if len(set(rooms)) != len(rooms):
        raise ValueError("rooms must not contain duplicates")
    if split == "diagnostic" and list(rooms) != ["Area_1/office_10"]:
        raise ValueError("Diagnostic inference is fixed to Area_1/office_10")
    allowed = manifest[groups[split]]
    outside = set(rooms) - set(allowed)
    if outside:
        raise ValueError(f"Rooms are outside the {split} split: {sorted(outside)}")
    if "protocol" in raw_manifest and split != "diagnostic" and set(rooms) != set(allowed):
        raise ValueError(f"Area-holdout {split} rooms must match the complete declared split")
    return list(rooms)


def _teacher_mapping(teacher_index, teacher_roots, index=None):
    paths, records, unavailable = {}, {}, {}
    if teacher_index is not None:
        index_path = _path(teacher_index)
        if index is None:
            index = json.loads(index_path.read_text())
        if not isinstance(index, dict) or not isinstance(index.get("rooms"), list):
            raise ValueError("teacher_index must contain a rooms list")
        seen = set()
        for record in index["rooms"]:
            if not isinstance(record, dict) or "room_id" not in record:
                raise ValueError("Invalid teacher index room record")
            room_id = record["room_id"]
            if not isinstance(room_id, str) or room_id in seen:
                raise ValueError(f"Invalid or duplicate teacher index room: {room_id}")
            seen.add(room_id)
            if record.get("status") == "NO_REGISTERED_VIEWS":
                unavailable[room_id] = record
                continue
            if record.get("status") != "VERIFIED":
                continue
            if room_id in paths:
                raise ValueError(f"Duplicate teacher index room: {room_id}")
            paths[room_id] = _path(record["root"], index_path.parent)
            records[room_id] = record
    if teacher_roots is not None:
        if not isinstance(teacher_roots, dict):
            raise ValueError("teacher_roots must map room IDs to exact dense cache directories")
        for room_id, root in teacher_roots.items():
            paths[room_id] = _path(root)
            records.pop(room_id, None)
            unavailable.pop(room_id, None)
    return paths, records, unavailable


def _verified_teacher(root, room_id, record=None):
    metadata_path, verification_path = root / "metadata.json", root / "verification.json"
    if not metadata_path.is_file() or not verification_path.is_file():
        return False
    metadata = json.loads(metadata_path.read_text())
    verification = json.loads(verification_path.read_text())
    if verification.get("status") != "PASS":
        return False
    if metadata.get("room_id") != room_id or verification.get("room_id") != room_id:
        raise ValueError(f"Teacher room identity differs for {room_id}")
    metadata_hash = sha256(metadata_path)
    if verification.get("metadata_sha256") != metadata_hash:
        raise ValueError(f"Teacher verification metadata SHA256 mismatch for {room_id}")
    if record is not None:
        for name, actual in (("metadata_sha256", metadata_hash),
                             ("verification_sha256", sha256(verification_path))):
            if record.get(name) != actual:
                raise ValueError(f"Teacher index {name} mismatch for {room_id}")
    if metadata.get("valid_points", 0) < 1:
        return False
    for filename in ("teacher_features.npy", "point_ids.npy", "valid_mask.npy", "view_counts.npy"):
        if not (root / filename).is_file():
            raise FileNotFoundError(root / filename)
    return True


class _RoomDataset(Dataset):
    """Open room arrays and validate identity once in each process."""
    class_names = CLASSES
    num_classes = len(CLASSES)

    def _configure_rooms(self, room_cache_root, rooms, split_path, split, transform, trusted_split_sha256):
        if transform not in (None, []):
            raise ValueError("Transforms after point-ID sampling are disabled")
        self.room_cache_root = _path(room_cache_root)
        self.split_path = _path(split_path)
        self.split = split
        payload = self.split_path.read_bytes()
        if trusted_split_sha256 is not None and hashlib.sha256(payload).hexdigest() != trusted_split_sha256:
            raise ValueError("Manifest differs from independently trusted SHA256")
        manifest = json.loads(payload)
        self.room_ids = _checked_rooms(rooms, split_path, split, manifest=manifest)
        self._sealed_protocol = manifest.get("protocol")
        self._sealed_sources = manifest["source_rooms"] if self._sealed_protocol is not None else None
        self._sealed_teacher_index = None
        self.rooms = self.room_ids
        self.data_list = self.room_ids
        self._pid = None
        self._loaded = {}
        self._teachers = {}
        self._rng = None
        return manifest

    def _reset_process(self):
        if self._pid != os.getpid():
            self._loaded, self._teachers, self._rng = {}, {}, None
            self._geometry = {}
            self._pid = os.getpid()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_loaded={}, _teachers={}, _geometry={}, _rng=None, _pid=None)
        return state

    def _room_path(self, room_id):
        nested = self.room_cache_root / "rooms" / room_id
        direct = self.room_cache_root / room_id
        return nested if (nested / "metadata.json").is_file() else direct

    def _get_room(self, room_id):
        self._reset_process()
        if room_id in self._loaded:
            return self._loaded[room_id]
        path = self._room_path(room_id)
        metadata_bytes = (path / "metadata.json").read_bytes()
        metadata = json.loads(metadata_bytes)
        n = metadata.get("num_points")
        if type(n) is not int or n < 1 or n > np.iinfo(np.int32).max:
            raise ValueError("Source num_points must be a positive int32-sized integer")
        if metadata.get("source", {}).get("room_id") != room_id:
            raise ValueError(f"Source room identity differs: {room_id}")
        expected = metadata.get("cache_sha256")
        if not isinstance(expected, dict) or set(expected) != set(_ARRAYS):
            raise ValueError(f"Missing source room SHA256 metadata: {room_id}")
        if self._sealed_sources is not None:
            sealed = self._sealed_sources[room_id]
            if (hashlib.sha256(metadata_bytes).hexdigest() != sealed["metadata_sha256"]
                    or n != sealed["num_points"] or expected != sealed["cache_sha256"]):
                raise ValueError(f"Source room differs from the sealed protocol: {room_id}")
        if getattr(self, "phase", None) == "distill" and self.use_teacher:
            if (self._sealed_teacher_index is not None
                    and sha256(self._sealed_teacher_index) != self._sealed_protocol["teacher_index_sha256"]):
                raise ValueError("Teacher index differs from the sealed protocol")
            root = self.teacher_roots[room_id]
            if not _verified_teacher(root, room_id, self._teacher_records.get(room_id)):
                raise ValueError(f"Teacher cache is no longer verified: {room_id}")
            teacher = AlignedTeacherCache(root, room_cache=path)
            if (self._sealed_protocol is not None
                    and teacher_policy(teacher.metadata) != self._sealed_protocol["teacher_policy"]):
                raise ValueError(f"Teacher policy differs from the sealed protocol: {room_id}")
            teacher.validate_artifacts()
            if teacher.metadata["source_room_sha256"] != expected:
                raise ValueError("Teacher source digests differ from source room metadata")
            self._teachers[room_id] = teacher
        else:
            for filename in _ARRAYS:
                if sha256(path / filename) != expected[filename]:
                    raise ValueError(f"Source {filename} SHA256 mismatch for {room_id}")
        arrays = {filename[:-4]: np.load(path / filename, mmap_mode="r", allow_pickle=False)
                  for filename in _ARRAYS}
        for name, shape in (("xyz", (n, 3)), ("rgb", (n, 3)), ("labels", (n,)), ("instance", (n,))):
            if arrays[name].shape != shape:
                raise ValueError(f"Source {name} shape differs for {room_id}")
        if arrays["xyz"].dtype.kind != "f" or not np.isfinite(arrays["xyz"]).all():
            raise ValueError("Room XYZ must contain finite floating coordinates")
        if arrays["rgb"].dtype != np.uint8:
            raise ValueError("Room RGB must be uint8")
        if arrays["labels"].dtype.kind not in "iu" or np.any(arrays["labels"] < 0) or np.any(arrays["labels"] >= len(CLASSES)):
            raise ValueError("Room labels must be integer S3DIS class IDs")
        if metadata.get("class_names", CLASSES) != CLASSES:
            raise ValueError("Room class ordering differs from Meltem S3DIS classes")
        area, name = room_id.split("/")
        room = Room(area, name, arrays["xyz"], arrays["rgb"], arrays["labels"], arrays["instance"],
                    objects=metadata.get("objects", []))
        self._loaded[room_id] = room
        return room

    def get_data_name(self, index):
        return self.room_ids[index % len(self.room_ids)].replace("/", "__")


@DATASETS.register_module()
class CachedS3DISBlocks(_RoomDataset):
    """Meltem block sampling followed by dense-cache gather at original row IDs."""

    def __init__(self, room_cache_root, rooms, split_path, phase="distill", npoints=1024,
                 samples_per_epoch=256, teacher_index=None, teacher_roots=None,
                 seed=0, loop=1, block_size=1.5, voxel_size=.02, transform=None,
                 allow_missing_teacher_rooms=False, use_teacher=True, geometry_root=None, normal_settings=None, deterministic_epoch=False, drop_pretrain_labels=False, trusted_split_sha256=None):
        if phase not in ("distill", "finetune", "val"):
            raise ValueError("phase must be distill, finetune, or val")
        self.deterministic_epoch = deterministic_epoch
        self._epoch = torch.zeros(1,dtype=torch.int64)
        if deterministic_epoch:
            self._epoch.share_memory_()
        self.drop_pretrain_labels = drop_pretrain_labels
        self.phase = phase
        self.use_teacher = use_teacher
        self.geometry_root = _path(geometry_root) if geometry_root else None
        from .geometry import NormalSettings
        self.normal_settings = NormalSettings(**(normal_settings or {}))
        self._geometry = {}
        split = {"distill": "distill", "finetune": "train", "val": "val"}[phase]
        manifest = self._configure_rooms(room_cache_root, rooms, split_path, split, transform, trusted_split_sha256)
        self.requested_rooms = list(self.room_ids)
        self.npoints = _positive_int(npoints, "npoints")
        self.samples_per_epoch = _positive_int(samples_per_epoch, "samples_per_epoch")
        self.loop = _positive_int(loop, "loop")
        if not np.isfinite(block_size) or block_size <= 0 or not np.isfinite(voxel_size) or voxel_size < 0:
            raise ValueError("block_size must be positive and voxel_size nonnegative")
        self.block_size, self.voxel_size = float(block_size), float(voxel_size)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed = seed
        if type(allow_missing_teacher_rooms) is not bool:
            raise ValueError("allow_missing_teacher_rooms must be a bool")
        self.excluded_rooms = []
        self.teacher_roots, self._teacher_records = {}, {}
        if phase == "distill" and allow_missing_teacher_rooms and self._sealed_protocol is not None:
            raise ValueError("Reference membership cannot shrink on missing teacher rooms")
        checked_index = None
        if phase == "distill" and self._sealed_protocol and (use_teacher or trusted_split_sha256 is None):
            if not teacher_index or teacher_roots is not None:
                raise ValueError("Area-holdout distillation requires its sealed teacher_index without overrides or independently trusted manifest SHA256 for geometry")
            from .protocol import verify_cohort_index
            checked_index = verify_cohort_index(_path(teacher_index), manifest)
        if phase == "distill" and use_teacher:
            if teacher_index is None and teacher_roots is None:
                raise ValueError("Distillation requires teacher_index or teacher_roots")
            if self._sealed_protocol is not None:
                if teacher_index is None or teacher_roots is not None:
                    raise ValueError("Area-holdout distillation requires its sealed teacher_index without overrides")
                self._sealed_teacher_index = _path(teacher_index)
                if sha256(self._sealed_teacher_index) != self._sealed_protocol["teacher_index_sha256"]:
                    raise ValueError("Teacher index differs from the sealed protocol")
                teacher_index = self._sealed_teacher_index
            paths, records, unavailable = _teacher_mapping(teacher_index, teacher_roots, checked_index)
            included = []
            for room_id in self.room_ids:
                if room_id in unavailable:
                    if not allow_missing_teacher_rooms:
                        raise ValueError(
                            f"Requested training room has NO_REGISTERED_VIEWS: {room_id}; "
                            "use the same cache-valid split for distillation and supervised training, "
                            "or explicitly allow_missing_teacher_rooms=True for a different protocol"
                        )
                    self.excluded_rooms.append(dict(room_id=room_id, reason="NO_REGISTERED_VIEWS"))
                    continue
                if room_id not in paths or not _verified_teacher(paths[room_id], room_id, records.get(room_id)):
                    raise ValueError(f"Requested training room has missing or unverified teacher targets: {room_id}")
                if self._sealed_protocol is not None:
                    metadata = json.loads((paths[room_id] / "metadata.json").read_text())
                    if teacher_policy(metadata) != self._sealed_protocol["teacher_policy"]:
                        raise ValueError(f"Teacher policy differs from the sealed protocol: {room_id}")
                included.append(room_id)
                self.teacher_roots[room_id] = paths[room_id]
                if room_id in records:
                    self._teacher_records[room_id] = records[room_id]
            if self.excluded_rooms:
                warnings.warn("Distillation excludes rooms declared NO_REGISTERED_VIEWS: " +
                              ", ".join(row["room_id"] for row in self.excluded_rooms), stacklevel=2)
            if not included:
                raise ValueError("No selected training room has verified teacher targets")
            self.room_ids = included
            self.rooms = self.room_ids
            self.data_list = self.room_ids
        self.selection = dict(phase=phase, requested_rooms=self.requested_rooms,
                              included_rooms=list(self.room_ids), excluded_rooms=self.excluded_rooms)

    def __len__(self):
        return self.samples_per_epoch * self.loop

    def set_epoch(self, epoch):
        self._epoch[0] = epoch

    def _sample_seed(self, index):
        self._reset_process()
        if self.deterministic_epoch:
            return int(np.random.SeedSequence([self.seed, int(self._epoch[0]), index]).generate_state(1)[0])
        if self.phase == "val":
            return int(np.random.SeedSequence([self.seed, index]).generate_state(1)[0])
        if self._rng is None:
            worker = get_worker_info()
            worker_seed = worker.seed if worker is not None else 0
            self._rng = np.random.default_rng(np.random.SeedSequence([self.seed, worker_seed]))
        return int(self._rng.integers(0, 2 ** 32, dtype=np.uint32))

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError(index)
        room_id = self.room_ids[index % len(self.room_ids)]
        room = self._get_room(room_id)
        features, segment, info = make_sample(room, n=self.npoints, block=self.block_size,
                                             voxel=self.voxel_size, seed=self._sample_seed(index))
        ids = np.asarray(info["indices"], dtype=np.int64)
        result = dict(coord=torch.from_numpy(features[:, :3].copy()),
                      feat=torch.from_numpy(features),
                      segment=torch.from_numpy(np.asarray(segment, dtype=np.int64)),
                      point_ids=torch.from_numpy(ids), offset=torch.tensor([len(ids)], dtype=torch.int64),
                      room_id=room_id)
        if self.phase == "distill" and self.use_teacher:
            targets = self._teachers[room_id].gather(ids)
            result["teacher_features"] = torch.from_numpy(targets["teacher_features"])
            result["valid_mask"] = torch.from_numpy(targets["valid_mask"])
        if self.phase == "distill":
            if self.drop_pretrain_labels:
                result.pop("segment")
            if self.geometry_root:
                from .geometry import GeometryCache
                if room_id not in self._geometry:
                    cache = GeometryCache(self.geometry_root / room_id, self._room_path(room_id), room_id, self.normal_settings)
                    if cache.metadata["valid_points"] == 0:
                        raise ValueError(f"Entirely invalid requested geometry objective: {room_id}")
                    self._geometry[room_id] = cache
                result.update({key: torch.from_numpy(value) for key,value in self._geometry[room_id].gather(ids).items()})
        return result


@DATASETS.register_module()
class S3DISRoomFragments(_RoomDataset):
    """Bounded XY-cell fragments; every selected original point occurs once."""

    def __init__(self, room_cache_root, rooms, split_path, max_points=2048,
                 block_size=1.5, smoke_max_points=None, transform=None, loop=1, seed=0,
                 split="val", trusted_split_sha256=None):
        if split not in ("val", "test", "diagnostic"):
            raise ValueError("Room fragment split must be val or test")
        self._configure_rooms(room_cache_root, rooms, split_path, split, transform, trusted_split_sha256)
        self.max_points = _positive_int(max_points, "max_points")
        if not np.isfinite(block_size) or block_size <= 0:
            raise ValueError("block_size must be positive and finite")
        self.block_size = float(block_size)
        if smoke_max_points is not None:
            _positive_int(smoke_max_points, "smoke_max_points")
        self.smoke_max_points = smoke_max_points
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed = seed
        _positive_int(loop, "loop")
        self.loop = 1
        self.test_mode = True

    def __len__(self):
        return len(self.room_ids)

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError(index)
        room_id = self.room_ids[index]
        room = self._get_room(room_id)
        n = len(room)
        if self.smoke_max_points is not None and self.smoke_max_points < n:
            selected = np.linspace(0, n - 1, self.smoke_max_points, dtype=np.int64)
        else:
            selected = np.arange(n, dtype=np.int64)
        xyz = room.xyz[selected]
        minimum = room.xyz.min(0)
        maximum_xy = room.xyz[:, :2].max(0)
        cells = np.floor((xyz[:, :2] - minimum[:2]) / self.block_size).astype(np.int64)
        order = np.lexsort((selected, cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_cells, axis=0), axis=1)) + 1, len(order)]
        fragments = []
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            center = minimum[:2] + (sorted_cells[start] + .5) * self.block_size
            low, high = minimum[:2] + self.block_size / 2, maximum_xy - self.block_size / 2
            center = np.where(high >= low, np.clip(center, low, high), (minimum[:2] + maximum_xy) / 2)
            origin = np.array([*center, minimum[2]])
            # Randomize across the whole spatial cell before bounded chunks.
            # A stable room/cell seed keeps fragments identical across processes.
            seed_key = json.dumps([room_id, int(sorted_cells[start, 0]),
                                   int(sorted_cells[start, 1]), self.seed]).encode()
            cell_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:16], "little")
            cell_order = order[start:stop].copy()
            np.random.default_rng(cell_seed).shuffle(cell_order)
            for offset in range(0, len(cell_order), self.max_points):
                selected_positions = cell_order[offset:offset + self.max_points]
                room_point_ids = selected[selected_positions]
                features = np.hstack([room.xyz[room_point_ids] - origin,
                                      room.rgb[room_point_ids] / 255.]).astype(np.float32)
                fragments.append(dict(coord=torch.from_numpy(features[:, :3].copy()),
                                      feat=torch.from_numpy(features),
                                      index=torch.from_numpy(selected_positions.copy()),
                                      point_ids=torch.from_numpy(room_point_ids.copy()),
                                      offset=torch.tensor([len(room_point_ids)], dtype=torch.int64)))
        indices = np.concatenate([fragment["index"].numpy() for fragment in fragments])
        visits = np.bincount(indices, minlength=len(selected))
        if len(indices) != len(selected) or len(visits) != len(selected) or not np.all(visits == 1):
            raise ValueError("Evaluation fragments must cover each selected point exactly once")
        original_ids = np.concatenate([fragment["point_ids"].numpy() for fragment in fragments])
        if not np.array_equal(np.sort(original_ids), selected):
            raise ValueError("Evaluation fragments changed original point identity")
        return dict(fragment_list=fragments,
                    segment=np.asarray(room.labels[selected], dtype=np.int64),
                    name=self.get_data_name(index), room_id=room_id,
                    original_point_ids=selected, original_num_points=n,
                    evaluated_points=len(selected), coverage_fraction=len(selected) / n,
                    smoke=bool(len(selected) < n), unique_coverage_verified=True)
