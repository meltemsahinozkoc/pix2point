"""Per-point DINOv2 teacher targets from registered views, aligned to the S3DIS room cache order.

For point p with valid views V(p): z_pv = normalize(f_pv), t_p = normalize(mean_v z_pv).
A view is valid for p when p is in front of the camera, projects inside the image, the depth pixel is
present, and |z_cam - depth| <= depth_tolerance. f_pv is the teacher patch feature containing the
projected pixel (direct assignment). Points with no valid view are invalid and excluded from distillation.
Semantic labels are never read here.

Row i of every target array is raw point i of the room cache (`xyz.npy`), i.e. the annotation-file
concatenation order defined in baseline.data; the cache stores the SHA256 of the xyz.npy it was built from.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from baseline.common import sha256, write_json
from distillation.stanford2d3ds import project, visibility
from distillation.teacher import Preprocess, pixel_to_patch

TARGET_FILES = ("target", "valid", "n_views")
OBSERVATION_FILES = ("obs_point", "obs_view", "obs_uv", "obs_patch")
EPS = 1e-6
GATHER_CHUNK = 262_144


def build_room_targets(xyz: np.ndarray, cameras: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
                       features: np.ndarray, pre: Preprocess, convention: str, depth_tolerance: float,
                       device: str = "cpu", keep_observations: bool = True,
                       policy: dict | None = None) -> dict:
    """xyz (N,3); cameras yields (K, RT, depth (H,W)) per view in feature order; features (V,C,G,G)."""
    if policy is not None:
        from distillation.p2 import build_room_targets_p2, is_baseline_policy
        if not is_baseline_policy(policy):
            return build_room_targets_p2(
                xyz, cameras, features, pre, convention, depth_tolerance, device, keep_observations, policy)
    N, V, C = len(xyz), len(features), features.shape[1]
    dev = torch.device(device)
    total = torch.zeros(N, C, dtype=torch.float32, device=dev)
    count = torch.zeros(N, dtype=torch.int32, device=dev)
    observations = {name: [] for name in OBSERVATION_FILES}
    per_view = []
    seen = 0
    for v, (K, RT, depth) in enumerate(cameras):
        if v >= V:
            raise ValueError("more cameras than feature maps")
        seen += 1
        uv, z = project(xyz, K, RT, convention)
        vis = visibility(uv, z, depth, depth_tolerance)
        idx = np.flatnonzero(vis["consistent"])
        per_view.append({"view": v, "front": int(vis["front"].sum()), "inside": int(vis["inside"].sum()),
                         "has_depth": int(vis["has_depth"].sum()), "valid": len(idx)})
        if not len(idx):
            continue
        patch = pixel_to_patch(uv[idx], depth.shape, pre)
        fmap = torch.from_numpy(np.array(features[v], dtype=np.float32)).to(dev)               # (C, G, G), copied off the mmap
        # Normalising each patch vector once equals normalising every gathered copy of it.
        units = F.normalize(fmap, dim=0, eps=EPS).reshape(C, -1).T.contiguous()                  # (G*G, C)
        flat = torch.from_numpy(patch[:, 0] * fmap.shape[2] + patch[:, 1]).to(dev)
        tidx = torch.from_numpy(idx).to(dev)
        for s in range(0, len(idx), GATHER_CHUNK):   # bounded temporaries for views that see millions of points
            total.index_add_(0, tidx[s:s + GATHER_CHUNK], units[flat[s:s + GATHER_CHUNK]])
        count.index_add_(0, tidx, torch.ones_like(tidx, dtype=torch.int32))
        if keep_observations:
            observations["obs_point"].append(idx.astype(np.int64))
            observations["obs_view"].append(np.full(len(idx), v, np.int32))
            observations["obs_uv"].append(uv[idx].astype(np.float32))
            observations["obs_patch"].append(patch.astype(np.int16))
    if seen != V:
        raise ValueError(f"{V} feature maps but {seen} cameras")
    has_view = count > 0
    total.div_(count.clamp(min=1)[:, None].float())       # in place: mean of unit vectors (zero where no view)
    norm = total.norm(dim=1)
    # Opposed unit vectors can average to ~0: the mean direction is then undefined, so the point is invalid.
    valid = has_view & (norm > EPS)
    total.div_(torch.where(valid, norm, torch.ones_like(norm))[:, None])
    total[~valid] = 0.
    n_views = count.cpu().numpy()
    result = {"target": total.cpu().half().numpy(), "valid": valid.cpu().numpy(),
              "n_views": n_views.astype(np.int16), "per_view": per_view,
              "degenerate_mean_points": int((has_view & ~valid).sum())}
    if keep_observations:
        for name, parts in observations.items():
            empty = {"obs_point": np.int64, "obs_view": np.int32, "obs_uv": np.float32, "obs_patch": np.int16}[name]
            shape = {"obs_uv": (0, 2), "obs_patch": (0, 2)}.get(name, (0,))
            result[name] = np.concatenate(parts) if parts else np.zeros(shape, empty)
    result["stats"] = target_stats(result["valid"], n_views)
    return result


def target_stats(valid: np.ndarray, n_views: np.ndarray) -> dict:
    hist = np.bincount(np.minimum(n_views, 10), minlength=11)
    return {"num_points": int(len(valid)), "valid_points": int(valid.sum()),
            "coverage": float(valid.mean()) if len(valid) else 0.,
            "views_per_valid_point_mean": float(n_views[valid].mean()) if valid.any() else 0.,
            "views_per_valid_point_median": float(np.median(n_views[valid])) if valid.any() else 0.,
            "single_view_points": int(((n_views == 1) & valid).sum()),
            "multi_view_points": int(((n_views > 1) & valid).sum()),
            "n_views_histogram": {("10+" if i == 10 else str(i)): int(c) for i, c in enumerate(hist)}}


# ----------------------------------------------------------------------------- cache
def save_room_targets(root: Path, room_id: str, result: dict, metadata: dict) -> Path:
    """Atomic write; refuses to overwrite an existing room."""
    target_dir = Path(root) / "rooms" / room_id
    if target_dir.exists():
        raise FileExistsError(f"target cache exists: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}-", dir=target_dir.parent))
    try:
        names = TARGET_FILES + tuple(n for n in OBSERVATION_FILES if n in result)
        for name in names:
            np.save(staging / f"{name}.npy", result[name], allow_pickle=False)
        write_json(staging / "metadata.json", {**metadata, "room_id": room_id, "num_points": len(result["valid"]),
                                               "stats": result["stats"], "per_view": result["per_view"],
                                               "degenerate_mean_points": result["degenerate_mean_points"],
                                               "cache_sha256": {f"{n}.npy": sha256(staging / f"{n}.npy") for n in names}})
        staging.rename(target_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return target_dir


class TargetStore:
    """mmap LRU of per-room targets, checked against the S3DIS room cache it must align with."""

    def __init__(self, target_root: Path, s3dis_cache_root: Path, capacity: int = 64, verify: bool = True):
        self.root, self.s3dis_root = Path(target_root), Path(s3dis_cache_root)
        self.capacity, self.verify = capacity, verify
        self.rooms: OrderedDict[str, dict] = OrderedDict()
        self.verified: set[str] = set()  # file hashes are checked once per room, not on every LRU reload

    def has(self, room_id: str) -> bool:
        return (self.root / "rooms" / room_id / "metadata.json").is_file()

    def metadata(self, room_id: str) -> dict:
        return json.loads((self.root / "rooms" / room_id / "metadata.json").read_text())

    def get(self, room_id: str) -> dict:
        if room_id in self.rooms:
            self.rooms.move_to_end(room_id)
            return self.rooms[room_id]
        directory = self.root / "rooms" / room_id
        meta = self.metadata(room_id)
        room_meta = json.loads((self.s3dis_root / "rooms" / room_id / "metadata.json").read_text())
        if meta["num_points"] != room_meta["num_points"]:
            raise ValueError(f"{room_id}: {meta['num_points']} targets for {room_meta['num_points']} cached points")
        if meta["s3dis_xyz_sha256"] != room_meta["cache_sha256"]["xyz.npy"]:
            raise ValueError(f"{room_id}: targets were built from a different xyz.npy")
        if self.verify and room_id not in self.verified:
            for name in TARGET_FILES:
                if sha256(directory / f"{name}.npy") != meta["cache_sha256"][f"{name}.npy"]:
                    raise ValueError(f"{room_id}: corrupt target cache {name}.npy")
            self.verified.add(room_id)
        room = {name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in TARGET_FILES}
        room["metadata"] = meta
        self.rooms[room_id] = room
        if len(self.rooms) > self.capacity:
            self.rooms.popitem(last=False)
        return room
