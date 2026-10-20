"""Minimal S3DIS (Stanford3dDataset_v1.2) utilities: discovery, parsing, labelling, sampling.

Layout on disk (verified):  <root>/Area_k/<room>/<room>.txt            whole room, "x y z r g b"
                            <root>/Area_k/<room>/Annotations/<class>_<i>.txt   one object per file
Annotation files are the label source; the whole-room file carries no labels.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
CLUTTER = CLASS_ID["clutter"]
ROOT_NAME = "Stanford3dDataset_v1.2"
_OBJECT_FILE = re.compile(r"^([A-Za-z]+)_(\d+)\.txt$")  # excludes 'wall_3 (1).txt', '*:Zone.Identifier'


# ----------------------------------------------------------------------------- discovery
def find_root(root: str | os.PathLike | None = None) -> Path:
    """Resolve the dataset root: argument, then $S3DIS_ROOT, then common local locations."""
    repo = Path(__file__).resolve().parents[2]
    home = Path.home()
    candidates = [root, os.environ.get("S3DIS_ROOT")]
    candidates += [base / ROOT_NAME for base in (repo / "data", repo.parent / "data", Path.cwd() / "data",
                                                 home / "Downloads", home / "data", home / "datasets")]
    for c in candidates:
        if not c:
            continue
        p = Path(c).expanduser()
        if p.is_dir() and any(p.glob("Area_*")):
            return p
        if c is root or c == os.environ.get("S3DIS_ROOT"):
            raise FileNotFoundError(f"{p} is not an S3DIS root (expected Area_1 ... Area_6 inside).")
    raise FileNotFoundError(f"{ROOT_NAME} not found. Set S3DIS_ROOT to the directory containing Area_1 ... Area_6.")


def list_areas(root: Path) -> list[str]:
    return sorted(p.name for p in Path(root).glob("Area_*") if p.is_dir())


def list_rooms(root: Path, area: str) -> list[str]:
    """Rooms are subdirectories holding <room>/<room>.txt."""
    base = Path(root) / area
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / f"{p.name}.txt").is_file())


def object_files(room_dir: Path) -> tuple[list[Path], list[str]]:
    """Return (valid object files sorted by class then index, ignored file names)."""
    ann = Path(room_dir) / "Annotations"
    if not ann.is_dir():
        raise FileNotFoundError(f"No Annotations/ directory in {room_dir}")
    valid, ignored = [], []
    for p in ann.iterdir():
        (valid if _OBJECT_FILE.match(p.name) else ignored).append(p)
    key = lambda p: (_OBJECT_FILE.match(p.name).group(1), int(_OBJECT_FILE.match(p.name).group(2)))
    return sorted(valid, key=key), sorted(p.name for p in ignored if not p.name.endswith("Zone.Identifier")
                                          and p.name != ".DS_Store")


def inventory(root: Path) -> list[dict]:
    """One row per room using directory listings only (no point data is read)."""
    rows = []
    for area in list_areas(root):
        for room in list_rooms(root, area):
            d = Path(root) / area / room
            ann = d / "Annotations"
            objs = [p for p in ann.iterdir() if _OBJECT_FILE.match(p.name)] if ann.is_dir() else []
            rows.append(dict(area=area, room=room, type=room.rsplit("_", 1)[0], annotated=bool(objs),
                             n_objects=len(objs), room_mb=round((d / f"{room}.txt").stat().st_size / 2**20, 1)))
    return rows


# ----------------------------------------------------------------------------- parsing
def read_xyzrgb(path: Path) -> np.ndarray:
    """Read a 6-column whitespace text file to float64 (N, 6). Raises with file:line on malformed rows."""
    path = Path(path)
    try:
        arr = pd.read_csv(path, sep=" ", header=None, dtype=np.float64, engine="c").to_numpy()
        if arr.ndim != 2 or arr.shape[1] != 6:
            raise ValueError(f"expected 6 columns, got shape {arr.shape}")
        return arr
    except (ValueError, pd.errors.ParserError) as exc:  # locate the offending line for a useful message
        with open(path, "rb") as f:
            for i, line in enumerate(f, 1):
                parts = line.split()
                try:
                    if len(parts) != 6:
                        raise ValueError
                    [float(x) for x in parts]
                except ValueError:
                    raise ValueError(f"{path}:{i}: malformed row {line[:80]!r}") from exc
        raise ValueError(f"{path}: {exc}") from exc


def class_id_from_name(name: str) -> tuple[int, bool]:
    """Map a file-name class to a 13-class id; unknown names (e.g. 'stairs') -> clutter, flagged True."""
    if name in CLASS_ID:
        return CLASS_ID[name], False
    return CLUTTER, True


@dataclass
class Room:
    area: str
    room: str
    xyz: np.ndarray            # (N, 3) float64, metres
    rgb: np.ndarray            # (N, 3) uint8
    labels: np.ndarray         # (N,) int64 in [0, 12]
    instance: np.ndarray       # (N,) int32 index into `objects`
    objects: list[str] = field(default_factory=list)       # annotation file stems, in concatenation order
    remapped: dict[str, int] = field(default_factory=dict)  # non-standard class name -> points mapped to clutter
    ignored_files: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.labels)


def load_room(root: Path, area: str, room: str) -> Room:
    """Load one room from its annotation files; xyz, rgb and labels come from the same rows, so are aligned."""
    d = Path(root) / area / room
    files, ignored = object_files(d)
    if not files:
        raise ValueError(f"{d}/Annotations contains no <class>_<i>.txt files")
    xyz, rgb, lab, inst, objects, remapped = [], [], [], [], [], {}
    for k, p in enumerate(files):
        a = read_xyzrgb(p)
        if not np.isfinite(a).all():
            raise ValueError(f"{p}: non-finite values")
        color = a[:, 3:]
        if color.min() < 0 or color.max() > 255 or not np.array_equal(color, np.round(color)):
            raise ValueError(f"{p}: RGB outside integer range [0, 255]")
        name = _OBJECT_FILE.match(p.name).group(1)
        cid, was_remapped = class_id_from_name(name)
        if was_remapped:
            remapped[name] = remapped.get(name, 0) + len(a)
        xyz.append(a[:, :3]); rgb.append(color.astype(np.uint8))
        lab.append(np.full(len(a), cid, np.int64)); inst.append(np.full(len(a), k, np.int32))
        objects.append(p.stem)
    return Room(area, room, np.vstack(xyz), np.vstack(rgb), np.concatenate(lab), np.concatenate(inst),
                objects, remapped, ignored)


def _row_order(a: np.ndarray) -> np.ndarray:
    return np.lexsort(a.T[::-1])


def compare_to_whole_room(r: Room, root: Path, whole: np.ndarray | None = None) -> dict:
    """Compare annotation-derived rows with <room>.txt: same count, same row multiset, same order."""
    if whole is None:
        whole = read_xyzrgb(Path(root) / r.area / r.room / f"{r.room}.txt")
    mine = np.hstack([r.xyz, r.rgb.astype(np.float64)])
    out = dict(whole_points=len(whole), annotation_points=len(mine), same_count=len(whole) == len(mine))
    out["same_order"] = out["same_count"] and bool(np.array_equal(whole, mine))
    out["same_rows_any_order"] = out["same_count"] and bool(
        np.array_equal(whole[_row_order(whole)], mine[_row_order(mine)]))
    return out


# ----------------------------------------------------------------------------- sampling
def random_indices(n_total: int, n: int, seed: int = 0) -> np.ndarray:
    """Sorted, deterministic indices; without replacement when possible, else with replacement."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=n, replace=n > n_total))


def voxel_indices(xyz: np.ndarray, voxel: float) -> np.ndarray:
    """First point index per occupied voxel (deterministic, removes density bias and exact duplicates)."""
    if voxel <= 0:
        raise ValueError("voxel must be > 0")
    keys = np.floor((xyz - xyz.min(0)) / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first)


def block_indices(xyz: np.ndarray, center_xy: np.ndarray, size: float) -> np.ndarray:
    """Indices of points inside a square XY block of side `size` (full height) around center_xy."""
    return np.flatnonzero((np.abs(xyz[:, :2] - center_xy) <= size / 2).all(1))


def make_sample(r: Room, n: int = 1024, block: float = 1.5, voxel: float = 0.02, seed: int = 0
                ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return features (n, 6) float32 = [xyz_norm, rgb/255], labels (n,) int64, and info.

    Strategy: pick a block centre at a seeded random point (clamped so the block stays inside the room
    footprint when the room is larger than the block) -> crop `block` x `block` m in XY ->
    voxel-thin (`voxel` m) -> seeded random n points (with replacement only if fewer remain).
    xyz convention: x, y centred on the block centre; z measured from the room's lowest point
    (floor ~ 0). Metric scale is kept (no unit-sphere rescale). RGB scaled to [0, 1].
    """
    rng = np.random.default_rng(seed)
    centre = r.xyz[rng.integers(len(r)), :2]
    mn, mx = r.xyz[:, :2].min(0), r.xyz[:, :2].max(0)
    lo, hi = mn + block / 2, mx - block / 2
    centre = np.where(hi >= lo, np.clip(centre, lo, hi), (mn + mx) / 2)
    inblock = block_indices(r.xyz, centre, block)
    keep = inblock[voxel_indices(r.xyz[inblock], voxel)] if voxel else inblock
    sel = keep[random_indices(len(keep), n, seed)]
    origin = np.array([*centre, r.xyz[:, 2].min()])
    feats = np.hstack([r.xyz[sel] - origin, r.rgb[sel] / 255.0]).astype(np.float32)
    info = dict(centre_xy=centre, origin=origin, n_block=len(inblock), n_after_voxel=len(keep),
                with_replacement=len(keep) < n, indices=sel)
    return feats, r.labels[sel], info


def to_tensors(feats: np.ndarray, labels: np.ndarray):
    """Torch tensors (N, 6) float32 / (N,) int64 if torch is installed; otherwise raises ImportError."""
    import torch
    return torch.from_numpy(feats), torch.from_numpy(labels)
