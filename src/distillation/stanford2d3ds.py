"""Stanford 2D-3D-S perspective frames: discovery, pose/depth/RGB loading and point projection.

Layout (official README): <area_dir>/data/{rgb,depth,pose}/camera_<uuid>_<room>_frame_<j>_domain_<rgb|depth|pose>.<png|json>
Images are 1080x1080. Depth is a 16-bit PNG in 1/512 m units with 2^16-1 marking missing values, measured as
z-depth relative to the camera plane. The README does not state the camera axis convention or whether
`camera_rt_matrix` maps world->camera, so projection takes an explicit `convention` that
scripts/check_registration.py measures on real frames before any teacher target is built.

Pixel coordinates are continuous: pixel (row i, column j) covers [j, j+1) x [i, i+1).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

DEPTH_SCALE = 512.0
DEPTH_MISSING = 2 ** 16 - 1
CAMERA_CONVENTIONS = ("w2c_opencv", "w2c_opengl", "c2w_opencv", "c2w_opengl")
# Tolerate single or double underscores around the room and domain fields.
_FRAME = re.compile(r"^camera_(?P<uuid>[0-9a-fA-F]+)_+(?P<room>.+?)_frame_(?P<frame>\d+)_domain_+"
                    r"(?P<domain>rgb|depth|pose)\.(?:png|json)$")


@dataclass(frozen=True)
class View:
    view_id: str        # "<area>/camera_<uuid>_<room>_frame_<j>", stable across modalities
    area: str           # 2D-3D-S area directory name, e.g. area_1
    room: str           # room name parsed from the file name, e.g. office_1
    rgb: Path
    depth: Path
    pose: Path


def parse_frame_name(name: str) -> dict | None:
    m = _FRAME.match(name)
    return m.groupdict() if m else None


def list_views(area_dir: str | Path) -> tuple[dict[str, list[View]], dict]:
    """Group complete (rgb, depth, pose) frames by room; report frames missing a modality."""
    area_dir = Path(area_dir)
    found: dict[tuple, dict[str, Path]] = {}
    unparsed = []
    for domain in ("rgb", "depth", "pose"):
        folder = area_dir / "data" / domain
        if not folder.is_dir():
            raise FileNotFoundError(f"missing {folder}")
        for p in folder.iterdir():
            info = parse_frame_name(p.name)
            if info is None or info["domain"] != domain:
                unparsed.append(str(p.relative_to(area_dir)))
                continue
            found.setdefault((info["room"], info["uuid"], int(info["frame"])), {})[domain] = p
    rooms: dict[str, list[View]] = {}
    incomplete = []
    for (room, uuid, frame), paths in sorted(found.items()):
        stem = f"camera_{uuid}_{room}_frame_{frame}"
        if set(paths) != {"rgb", "depth", "pose"}:
            incomplete.append({"view": stem, "present": sorted(paths)})
            continue
        rooms.setdefault(room, []).append(View(f"{area_dir.name}/{stem}", area_dir.name, room,
                                               paths["rgb"], paths["depth"], paths["pose"]))
    report = {"area_dir": str(area_dir), "rooms": len(rooms), "complete_views": sum(map(len, rooms.values())),
              "incomplete_views": incomplete, "unparsed_files": unparsed[:50], "unparsed_count": len(unparsed)}
    return rooms, report


def s3dis_area_name(area_dir_name: str) -> str:
    """area_1 -> Area_1. Area 5 is split into area_5a/area_5b in 2D-3D-S and is never used here."""
    m = re.fullmatch(r"area_(\d)", area_dir_name)
    if not m:
        raise ValueError(f"unsupported 2D-3D-S area directory {area_dir_name!r}")
    return f"Area_{m.group(1)}"


# ----------------------------------------------------------------------------- loading
def load_pose(path: str | Path) -> dict:
    """K (3,3) and the stored RT as a (3,4) float64 matrix, plus the raw camera location."""
    raw = json.loads(Path(path).read_text())
    K = np.asarray(raw["camera_k_matrix"], dtype=np.float64)
    RT = np.asarray(raw["camera_rt_matrix"], dtype=np.float64)
    if RT.shape == (4, 3):
        RT = RT.T
    elif RT.shape == (4, 4):
        RT = RT[:3]
    if K.shape != (3, 3) or RT.shape != (3, 4):
        raise ValueError(f"{path}: unexpected K {K.shape} or RT {RT.shape}")
    if not (np.isfinite(K).all() and np.isfinite(RT).all()):
        raise ValueError(f"{path}: nonfinite camera matrices")
    R = RT[:, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or abs(np.linalg.det(R) - 1) > 1e-4:
        raise ValueError(f"{path}: RT rotation block is not a proper rotation")
    location = np.asarray(raw.get("camera_location", [np.nan] * 3), dtype=np.float64)
    return {"K": K, "RT": RT, "camera_location": location, "room": raw.get("room")}


def load_depth(path: str | Path) -> np.ndarray:
    """(H, W) float32 metres; missing pixels are NaN."""
    from PIL import Image
    raw = np.asarray(Image.open(path))
    if raw.dtype != np.uint16 and raw.dtype != np.int32:
        raise ValueError(f"{path}: expected a 16-bit depth PNG, got {raw.dtype}")
    depth = raw.astype(np.float32) / DEPTH_SCALE
    depth[raw == DEPTH_MISSING] = np.nan
    return depth


def load_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


# ----------------------------------------------------------------------------- geometry
def world_to_camera(RT: np.ndarray, convention: str) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) such that x_cam = R x_world + t in OpenCV axes (x right, y down, z forward)."""
    if convention not in CAMERA_CONVENTIONS:
        raise ValueError(f"convention must be one of {CAMERA_CONVENTIONS}")
    R, t = RT[:, :3], RT[:, 3]
    if convention.startswith("c2w"):
        R, t = R.T, -R.T @ t
    if convention.endswith("opengl"):  # y up, looking down -z
        flip = np.diag([1., -1., -1.])
        R, t = flip @ R, flip @ t
    return R, t


def camera_center(RT: np.ndarray, convention: str) -> np.ndarray:
    R, t = world_to_camera(RT, convention)
    return -R.T @ t


def project(xyz: np.ndarray, K: np.ndarray, RT: np.ndarray, convention: str) -> tuple[np.ndarray, np.ndarray]:
    """World points (N,3) -> continuous pixel coords (N,2) as (u=column, v=row) and camera z (N,)."""
    R, t = world_to_camera(RT, convention)
    cam = np.asarray(xyz, dtype=np.float64) @ R.T + t
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uvw = cam @ K.T
        uv = uvw[:, :2] / uvw[:, 2:3]
    return uv, z


def visibility(uv: np.ndarray, z: np.ndarray, depth: np.ndarray, depth_tolerance: float) -> dict:
    """Validity stages per point: in front, in image bounds, depth present, depth consistent."""
    H, W = depth.shape
    front = z > 0
    inside = front & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    rows = np.zeros(len(z), np.int64)
    cols = np.zeros(len(z), np.int64)
    rows[inside] = np.floor(uv[inside, 1]).astype(np.int64)
    cols[inside] = np.floor(uv[inside, 0]).astype(np.int64)
    observed = np.full(len(z), np.nan, np.float32)
    observed[inside] = depth[rows[inside], cols[inside]]
    has_depth = inside & np.isfinite(observed)
    residual = np.full(len(z), np.nan, np.float32)
    residual[has_depth] = z[has_depth] - observed[has_depth]
    consistent = has_depth & (np.abs(residual) <= depth_tolerance)
    return {"front": front, "inside": inside, "has_depth": has_depth, "consistent": consistent,
            "residual": residual, "rows": rows, "cols": cols}
