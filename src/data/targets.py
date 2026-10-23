"""Per-room teacher targets keyed by point index, and lookup for sampled blocks.

Point identity: (area, room, point_index), where point_index is the row of the point in
`s3dis.load_room(...)` order (annotation files concatenated by class, then object index).
Only points with a valid teacher target are stored; every other point is invalid.

File format (one `.npz` per room, e.g. `<targets_dir>/Area_1/office_1.npz`):
    point_index  (M,)   int64, unique, sorted, in [0, n_points)
    features     (M, D) float16 or float32, D = 384 for DINOv2-S
    n_points     ()     int64, number of points in the room (guards against ordering mismatches)
    area, room, source  str   source names the producer, e.g. "dinov2_vits14" or "mock"
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RoomTargets:
    area: str
    room: str
    point_index: np.ndarray
    features: np.ndarray
    n_points: int
    source: str

    def __post_init__(self):
        self.point_index = np.asarray(self.point_index, dtype=np.int64)
        idx, f = self.point_index, self.features
        if idx.ndim != 1 or f.ndim != 2 or len(idx) != len(f):
            raise ValueError(f"point_index (M,) and features (M, D) required, got {idx.shape} and {f.shape}")
        if len(idx) and (idx[0] < 0 or idx[-1] >= self.n_points or np.any(np.diff(idx) <= 0)):
            raise ValueError("point_index must be unique, sorted, and within [0, n_points)")
        if not np.isfinite(f).all():
            raise ValueError("features contain non-finite values")

    @property
    def dim(self) -> int:
        return self.features.shape[1]

    def gather(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Targets for room point indices (n,) -> features (n, D) float32 (zeros where invalid), valid (n,) bool."""
        indices = np.asarray(indices, dtype=np.int64)
        pos = np.searchsorted(self.point_index, indices)
        pos_c = np.minimum(pos, max(len(self.point_index) - 1, 0))
        valid = (pos < len(self.point_index)) & (self.point_index[pos_c] == indices) if len(self.point_index) \
            else np.zeros(len(indices), bool)
        out = np.zeros((len(indices), self.dim), np.float32)
        out[valid] = self.features[pos_c[valid]]
        return out, valid


def save_targets(t: RoomTargets, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, point_index=t.point_index, features=t.features, n_points=np.int64(t.n_points),
             area=t.area, room=t.room, source=t.source)


def load_targets(path: str | Path, n_points: int | None = None) -> RoomTargets:
    """Load one room; pass `len(room)` as n_points to check the file was built for the same point set."""
    with np.load(path) as z:
        t = RoomTargets(str(z["area"]), str(z["room"]), z["point_index"], z["features"], int(z["n_points"]),
                        str(z["source"]))
    if n_points is not None and t.n_points != n_points:
        raise ValueError(f"{path}: built for {t.n_points} points, room has {n_points}")
    return t


def indices_from_xyz(room_xyz: np.ndarray, query_xyz: np.ndarray, resolution: float = 1e-3) -> np.ndarray:
    """Map query coordinates to room point indices by exact match on the 1 mm grid; -1 where absent.

    For correspondences produced against another point ordering of the same room (e.g. `<room>.txt`
    or a 2D-3D-S export in the same frame). Duplicate positions resolve to the lowest index.
    """
    rk = np.round(np.asarray(room_xyz, np.float64) / resolution).astype(np.int64)
    qk = np.round(np.asarray(query_xyz, np.float64) / resolution).astype(np.int64)
    lo = rk.min(0)
    span = rk.max(0) - lo + 1
    if np.prod(span.astype(float)) >= 2 ** 62:
        raise ValueError("room extent too large for packed keys")
    inside = np.all((qk >= lo) & (qk < lo + span), axis=1)

    def pack(k):
        k = k - lo
        return (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]

    rkey = pack(rk)
    order = np.argsort(rkey, kind="stable")
    sk = rkey[order]
    qkey = pack(np.where(inside[:, None], qk, lo))
    pos = np.minimum(np.searchsorted(sk, qkey), len(sk) - 1)
    found = inside & (sk[pos] == qkey)
    return np.where(found, order[pos], -1)
