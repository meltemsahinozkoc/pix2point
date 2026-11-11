"""Memory-mapped teacher targets indexed by original S3DIS room point IDs."""
from pathlib import Path, PurePosixPath
import json
import re
import numpy as np

from .config import sha256 as _sha256, _validation_state

_SOURCE_FILES = {"xyz.npy", "rgb.npy", "labels.npy", "instance.npy"}


def _hash_is_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


class AlignedTeacherCache:
    """Read cache rows without loading the complete feature matrix into RAM.

    Supplying room_cache additionally verifies the actual source-room files and
    source metadata by SHA256. Without it, source provenance is structurally
    checked but no claim is made that a caller's room has the same point order.
    Input IDs must refer to original, unsampled room-array rows.
    """
    def __init__(self, root, room_cache=None):
        self.root = Path(root)
        self.metadata = json.loads((self.root / "metadata.json").read_text())
        meta = self.metadata
        if not isinstance(meta, dict) or type(meta.get("schema_version")) is not int or meta["schema_version"] != 1:
            raise ValueError("Unsupported teacher cache schema_version; expected 1")
        room_id = meta.get("room_id")
        parts = PurePosixPath(room_id).parts if isinstance(room_id, str) else ()
        if len(parts) != 2 or re.fullmatch(r"Area_[1-6]", parts[0]) is None or parts[1] in (".", ".."):
            raise ValueError("metadata room_id must identify Area_N/room_name")
        self.room_id = room_id
        n = meta.get("num_points")
        if type(n) is not int or n < 0 or n > np.iinfo(np.int32).max:
            raise ValueError("metadata num_points must be a nonnegative int32-sized integer")
        if type(meta.get("feature_dim")) is not int or meta["feature_dim"] != 384:
            raise ValueError("metadata feature_dim must be 384")
        self.num_points = n
        self.feature_dim = 384
        source_hashes = meta.get("source_room_sha256")
        if not isinstance(source_hashes, dict) or set(source_hashes) != _SOURCE_FILES:
            raise ValueError("source_room_sha256 must contain xyz/rgb/labels/instance.npy")
        if not all(_hash_is_valid(v) for v in source_hashes.values()) or not _hash_is_valid(meta.get("source_metadata_sha256")):
            raise ValueError("source provenance must contain valid SHA256 digests")

        layout = {
            "teacher_features": ((n, 384), np.dtype("float16")),
            "valid_mask": ((n,), np.dtype("bool")),
            "view_counts": ((n,), np.dtype("uint16")),
            "point_ids": ((n,), np.dtype("int32")),
        }
        for name, (shape, dtype) in layout.items():
            array = np.load(self.root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(f"{name}.npy expected shape {shape}, dtype {dtype}; got {array.shape}, {array.dtype}")
            setattr(self, name, array)
        for start in range(0, n, 65536):
            stop = min(start + 65536, n)
            if not np.array_equal(self.point_ids[start:stop], np.arange(start, stop, dtype=np.int32)):
                raise ValueError("point_ids.npy must equal the original row indices arange(num_points)")
            if not np.array_equal(self.valid_mask[start:stop], self.view_counts[start:stop] > 0):
                raise ValueError("valid_mask must equal view_counts > 0")
        if room_cache is not None:
            self._validate_room(Path(room_cache))

    def _validate_room(self, room_cache):
        source_meta_path = room_cache / "metadata.json"
        if _sha256(source_meta_path) != self.metadata["source_metadata_sha256"].lower():
            raise ValueError("source room metadata.json SHA256 mismatch")
        source_meta = json.loads(source_meta_path.read_text())
        if source_meta.get("source", {}).get("room_id") != self.room_id:
            raise ValueError("source room_id does not match teacher cache room_id")
        if source_meta.get("num_points") != self.num_points:
            raise ValueError("source room num_points does not match teacher cache")
        for filename, expected in self.metadata["source_room_sha256"].items():
            if _sha256(room_cache / filename) != expected.lower():
                raise ValueError(f"source room {filename} SHA256 mismatch: point identity is unsafe")
        xyz = np.load(room_cache / "xyz.npy", mmap_mode="r", allow_pickle=False)
        if xyz.shape != (self.num_points, 3):
            raise ValueError("source xyz.npy must have shape (num_points, 3)")

    def gather(self, point_ids):
        """Return requested rows in caller order, retaining duplicates.

        teacher_features is float32 (K,384); valid_mask is bool (K,); and
        view_counts is uint16 (K,). Invalid teacher rows remain marked false.
        """
        ids = np.asarray(point_ids)
        if ids.ndim != 1:
            raise ValueError("point_ids must be a one-dimensional integer array")
        if ids.size == 0 and isinstance(point_ids, (list, tuple)):
            ids = ids.astype(np.int64)
        if ids.dtype.kind not in ("i", "u"):
            raise TypeError("point_ids must have an integer dtype (not bool/float/string)")
        if np.any(ids < 0) or np.any(ids >= self.num_points):
            raise IndexError("point_ids contain negative or out-of-range room row indices")
        ids = ids.astype(np.intp, copy=False)
        features = np.asarray(self.teacher_features[ids], dtype=np.float32)
        if not np.isfinite(features).all():
            raise ValueError("selected teacher feature rows contain non-finite values")
        return {
            "teacher_features": features,
            "valid_mask": np.asarray(self.valid_mask[ids], dtype=np.bool_),
            "view_counts": np.asarray(self.view_counts[ids], dtype=np.uint16),
        }


    def validate_artifacts(self):
        """Check recorded file digests and all feature rows before sharing."""
        expected_names = {"teacher_features.npy", "point_ids.npy", "view_counts.npy", "valid_mask.npy"}
        digests = self.metadata.get("artifact_sha256")
        if not isinstance(digests, dict) or set(digests) != expected_names:
            raise ValueError("artifact_sha256 must contain the four dense cache arrays")
        for name, expected in digests.items():
            if not _hash_is_valid(expected) or _sha256(self.root / name) != expected.lower():
                raise ValueError(f"Cache artifact {name} SHA256 mismatch")
        # Hashes above check each current file identity, even on a session hit.
        # Constructor checks (IDs, masks, counts and shapes) still always run.
        state = _validation_state.get()
        key = (self.root.resolve(), self.num_points, self.feature_dim,
               tuple(sorted((name, digest.lower()) for name, digest in digests.items())))
        if state is not None and key in state["feature_checks"]:
            return state["feature_checks"][key]
        max_norm_error = 0.0
        for start in range(0, self.num_points, 8192):
            sl = slice(start, start + 8192)
            block = np.asarray(self.teacher_features[sl], dtype=np.float32)
            valid = self.valid_mask[sl]
            if not np.isfinite(block).all():
                raise ValueError("Teacher features contain non-finite values")
            if np.count_nonzero(block[~valid]):
                raise ValueError("Invalid teacher rows must contain zeros")
            if valid.any():
                error = float(np.max(np.abs(np.linalg.norm(block[valid], axis=1) - 1)))
                max_norm_error = max(max_norm_error, error)
        if max_norm_error >= .001:
            raise ValueError(f"Teacher features are not L2 normalized: error {max_norm_error}")
        if state is not None:
            state["feature_checks"][key] = max_norm_error
        return max_norm_error


def export_room_targets(cache_root, room_cache, output_path):
    """Export sparse targets accepted by Meltem's load_targets Dataset helper.

    Arrays: point_index int64 (M,), features float16 (M,384), n_points scalar
    int64; area, room and source are scalar strings. A .npz.json sidecar records
    the source and output hashes. Existing files are never overwritten.
    """
    cache = AlignedTeacherCache(cache_root, room_cache=room_cache)
    cache.validate_artifacts()
    output_path = Path(output_path)
    if output_path.suffix != ".npz":
        raise ValueError("output_path must end in .npz")
    sidecar = output_path.with_name(output_path.name + ".json")
    if output_path.exists() or sidecar.exists():
        raise FileExistsError(f"Export already exists: {output_path}")
    ids = np.flatnonzero(cache.valid_mask).astype(np.int64)
    area, room = cache.room_id.split("/")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        np.savez(stream, point_index=ids,
                 features=np.asarray(cache.teacher_features[ids], dtype=np.float16),
                 n_points=np.asarray(cache.num_points, dtype=np.int64),
                 area=np.asarray(area), room=np.asarray(room),
                 source=np.asarray("dinov2_vits14 aligned mean-view targets"))
    metadata = dict(schema_version=1, room_id=cache.room_id, n_points=cache.num_points,
                    valid_points=len(ids), feature_dim=cache.feature_dim,
                    source_room_sha256=cache.metadata["source_room_sha256"],
                    source_metadata_sha256=cache.metadata["source_metadata_sha256"],
                    dense_metadata_sha256=_sha256(cache.root / "metadata.json"),
                    dense_artifact_sha256=cache.metadata["artifact_sha256"],
                    output_sha256=_sha256(output_path), output=str(output_path))
    with sidecar.open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    return metadata
