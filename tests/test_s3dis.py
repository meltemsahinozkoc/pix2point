import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
import s3dis  # noqa: E402


def _write(path: Path, rows: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, rows, fmt="%.6f")


@pytest.fixture
def root(tmp_path):
    """Area_1/room_1 with wall (3 pts), stairs (2 pts, non-standard), chair (2 pts) + junk files."""
    rng = np.random.default_rng(0)
    objs = {"wall_1": 3, "stairs_1": 2, "chair_1": 2}
    rows = {k: np.hstack([rng.uniform(0, 5, (n, 3)), rng.integers(0, 256, (n, 3))]) for k, n in objs.items()}
    room = tmp_path / "Area_1" / "room_1"
    for k, v in rows.items():
        _write(room / "Annotations" / f"{k}.txt", v)
    (room / "Annotations" / "wall_1 (1).txt").write_text("garbage")        # duplicate-style stray file
    (room / "Annotations" / "wall_1.txt:Zone.Identifier").write_text("x")  # Windows metadata
    # whole-room file in a different row order than the concatenated annotations
    _write(room / "room_1.txt", np.vstack(list(rows.values()))[::-1])
    return tmp_path


def test_discovery(root):
    assert s3dis.list_areas(root) == ["Area_1"]
    assert s3dis.list_rooms(root, "Area_1") == ["room_1"]
    inv = s3dis.inventory(root)
    assert inv[0]["annotated"] and inv[0]["n_objects"] == 3


def test_label_mapping_and_alignment(root):
    r = s3dis.load_room(root, "Area_1", "room_1")
    assert len(r) == 7 and r.xyz.shape == (7, 3) and r.rgb.dtype == np.uint8
    # object files sorted by (class, index): chair, stairs, wall
    assert r.objects == ["chair_1", "stairs_1", "wall_1"]
    assert r.labels.tolist() == [s3dis.CLASS_ID["chair"]] * 2 + [s3dis.CLUTTER] * 2 + [s3dis.CLASS_ID["wall"]] * 3
    assert r.remapped == {"stairs": 2}
    assert r.ignored_files == ["wall_1 (1).txt"]
    wall = s3dis.read_xyzrgb(root / "Area_1/room_1/Annotations/wall_1.txt")
    assert np.allclose(r.xyz[4:], wall[:, :3]) and np.array_equal(r.rgb[4:], wall[:, 3:].astype(np.uint8))
    assert set(r.labels) <= set(range(13)) and len(s3dis.CLASSES) == 13


def test_whole_room_comparison_is_order_agnostic(root):
    r = s3dis.load_room(root, "Area_1", "room_1")
    c = s3dis.compare_to_whole_room(r, root)
    assert c["same_count"] and c["same_rows_any_order"] and not c["same_order"]


def test_malformed_row_reports_location(root):
    p = root / "Area_1/room_1/Annotations/wall_1.txt"
    lines = p.read_text().splitlines()
    lines[1] = "1.0 2.0 3.0 10.0 20.0 3\x10.0"
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=r"wall_1\.txt:2"):
        s3dis.load_room(root, "Area_1", "room_1")


def test_invalid_rgb_and_missing_annotations(root):
    _write(root / "Area_1/room_1/Annotations/door_1.txt", np.array([[0, 0, 0, 300, 0, 0.0]]))
    with pytest.raises(ValueError, match="RGB"):
        s3dis.load_room(root, "Area_1", "room_1")
    (root / "Area_1/room_2").mkdir()
    with pytest.raises(FileNotFoundError):
        s3dis.load_room(root, "Area_1", "room_2")


def test_sampling_is_deterministic_and_aligned(root):
    rng = np.random.default_rng(1)
    n = 5000
    xyz = rng.uniform(0, 4, (n, 3))
    r = s3dis.Room("A", "r", xyz, rng.integers(0, 256, (n, 3), dtype=np.uint8), rng.integers(0, 13, n),
                   np.zeros(n, np.int32))
    f1, y1, i1 = s3dis.make_sample(r, n=256, block=2.0, voxel=0.05, seed=3)
    f2, y2, i2 = s3dis.make_sample(r, n=256, block=2.0, voxel=0.05, seed=3)
    f3, _, _ = s3dis.make_sample(r, n=256, block=2.0, voxel=0.05, seed=4)
    assert f1.shape == (256, 6) and y1.shape == (256,) and f1.dtype == np.float32
    assert np.array_equal(f1, f2) and np.array_equal(y1, y2) and not np.array_equal(f1, f3)
    idx = i1["indices"]
    assert np.array_equal(y1, r.labels[idx])                                   # labels follow sampling
    assert np.allclose(f1[:, :3] + i1["origin"], r.xyz[idx], atol=1e-5)        # normalisation invertible
    assert 0.0 <= f1[:, 3:].min() and f1[:, 3:].max() <= 1.0
    assert np.abs(f1[:, :2]).max() <= 1.0 + 1e-6                               # inside the 2 m block
    assert np.unique(idx).size == 256 and not i1["with_replacement"]


def test_sampling_with_replacement_when_sparse():
    assert s3dis.random_indices(10, 25, seed=0).shape == (25,)
    with pytest.raises(ValueError):
        s3dis.voxel_indices(np.zeros((3, 3)), 0)


def test_voxel_indices_dedups():
    xyz = np.array([[0, 0, 0], [0.001, 0, 0], [1, 1, 1.0]])
    assert s3dis.voxel_indices(xyz, 0.1).tolist() == [0, 2]


def test_find_root(monkeypatch, root, tmp_path):
    monkeypatch.setenv("S3DIS_ROOT", str(root))
    assert s3dis.find_root() == root
    monkeypatch.setenv("S3DIS_ROOT", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError):
        s3dis.find_root()


@pytest.mark.skipif(not os.environ.get("S3DIS_ROOT") and not any(
    (Path(s3dis.__file__).resolve().parents[2] / "data" / s3dis.ROOT_NAME).glob("Area_*")),
    reason="real S3DIS not available")
def test_real_room_office_1():
    root = s3dis.find_root()
    r = s3dis.load_room(root, "Area_1", "office_1")
    assert len(r) > 0 and set(r.labels) <= set(range(13))
    c = s3dis.compare_to_whole_room(r, root)
    assert c["same_rows_any_order"]
