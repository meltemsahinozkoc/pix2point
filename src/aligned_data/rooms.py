"""Prepare stable annotation-row arrays compatible with Meltem's S3DIS loader.

Ordering and label conventions follow pix2point src/data/s3dis.py, branch
mso-mt at 259b741f3dc628ec3f57980e3d44384c064caebc:
https://github.com/meltemsahinozkoc/pix2point/blob/259b741f3dc628ec3f57980e3d44384c064caebc/src/data/s3dis.py
"""
from pathlib import Path
import hashlib
import io
import json
import re
import shutil
import tempfile
import numpy as np
from .repairs import derived_annotation, known_duplicate

CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter"]
_OBJECT = re.compile(r"^([A-Za-z]+)_(\d+)\.txt$")
_LAYOUT = {"xyz": (np.dtype("float64"), 3), "rgb": (np.dtype("uint8"), 3),
           "labels": (np.dtype("int64"), None), "instance": (np.dtype("int32"), None)}


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def _object_files(directory, *, repair_root=None, repair_records=None):
    if not directory.is_dir():
        raise FileNotFoundError(f"Annotations directory missing: {directory}")
    files, unexpected = [], []
    for p in directory.iterdir():
        match = _OBJECT.fullmatch(p.name)
        if match and p.is_file():
            files.append(p)
        elif p.name != ".DS_Store" and not p.name.endswith("Zone.Identifier"):
            if repair_root is not None and p.is_file():
                record = known_duplicate(repair_root, p)
                if repair_records is not None:
                    repair_records.append(record)
            else:
                unexpected.append(p.name)
    if unexpected:
        raise ValueError(f"Unexpected annotation files: {sorted(unexpected)}")
    if not files:
        raise ValueError(f"No annotation files in {directory}")
    return sorted(files, key=lambda p: (_OBJECT.fullmatch(p.name)[1], int(_OBJECT.fullmatch(p.name)[2])))


def _validate_existing(target, source):
    meta = json.loads((target / "metadata.json").read_text())
    previous = meta.get("source", {})
    if previous.get("room_id") != source["room_id"] or previous.get("annotation_files") != source["annotation_files"]:
        raise ValueError("Room annotation source changed; use a new room_cache")
    if ("derived_input_repairs" in previous
            and previous["derived_input_repairs"] != source.get("derived_input_repairs")):
        raise ValueError("Existing derived-input repair provenance differs")
    n = meta.get("num_points")
    if type(n) is not int or n <= 0:
        raise ValueError("Existing room cache has invalid num_points")
    for name, (dtype, columns) in _LAYOUT.items():
        path = target / f"{name}.npy"
        if _sha256(path) != meta.get("cache_sha256", {}).get(path.name):
            raise ValueError(f"Existing room cache digest mismatch: {path.name}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = (n, columns) if columns else (n,)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Existing room cache layout mismatch: {path.name}")
    return target


def annotation_source(s3dis_root, room_id, *, allow_known_repairs=False):
    """Read-only source identity and guarded in-memory replacements."""
    root = Path(s3dis_root).expanduser().resolve()
    repairs, replacements = [], {}
    files = _object_files(root / room_id / "Annotations",
                          repair_root=root if allow_known_repairs else None,
                          repair_records=repairs)
    rows = []
    for path in files:
        if path.stat().st_size == 0:
            raise ValueError(f"Empty annotation file: {path}")
        data, record = derived_annotation(root, path) if allow_known_repairs else (None, None)
        if record is not None:
            replacements[path] = data
            repairs.append(record)
        rows.append({"path": path.relative_to(root).as_posix(),
                     "sha256": hashlib.sha256(data).hexdigest() if data is not None else _sha256(path)})
    source = dict(room_id=room_id, source_root=str(root), annotation_files=rows)
    if repairs:
        source["derived_input_repairs"] = sorted(repairs, key=lambda item: item["path"])
    return files, source, replacements


def prepare_room(s3dis_root, room_id, room_cache, *, allow_known_repairs=False):
    """Prepare one S3DIS Area_1..Area_6 room and return its exact output directory.

    Annotation files sort by class then numeric instance number; original rows
    are never reordered. Existing outputs are verified and reused. New outputs
    become visible only after all arrays and their metadata have been written.
    """
    if not isinstance(room_id, str) or re.fullmatch(r"Area_[1-6]/[A-Za-z]+_\d+", room_id) is None:
        raise ValueError("prepare_room requires an Area_1..Area_6/room_number ID")
    root = Path(s3dis_root).expanduser().resolve()
    target = Path(room_cache).expanduser().resolve()
    files, source, replacements = annotation_source(root, room_id, allow_known_repairs=allow_known_repairs)
    if target.exists():
        return _validate_existing(target, source)
    arrays = {name: [] for name in _LAYOUT}
    objects, offsets, remapped = [], [0], {}
    for index, path in enumerate(files):
        try:
            value = io.BytesIO(replacements[path]) if path in replacements else path
            rows = np.loadtxt(value, dtype=np.float64, ndmin=2)
        except (ValueError, UnicodeError) as error:
            raise ValueError(f"Malformed annotation file: {path}") from error
        if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all():
            raise ValueError(f"Expected finite nonempty XYZRGB rows in {path}")
        rgb = rows[:, 3:]
        if np.any(rgb < 0) or np.any(rgb > 255) or not np.array_equal(rgb, np.round(rgb)):
            raise ValueError(f"RGB must contain integers in [0,255]: {path}")
        label = _OBJECT.fullmatch(path.name)[1]
        class_id = CLASSES.index(label) if label in CLASSES else CLASSES.index("clutter")
        if label not in CLASSES:
            remapped[label] = remapped.get(label, 0) + len(rows)
        arrays["xyz"].append(rows[:, :3])
        arrays["rgb"].append(rgb.astype(np.uint8))
        arrays["labels"].append(np.full(len(rows), class_id, dtype=np.int64))
        arrays["instance"].append(np.full(len(rows), index, dtype=np.int32))
        objects.append(path.stem)
        offsets.append(offsets[-1] + len(rows))
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("Room point IDs exceed int32")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        for name, parts in arrays.items():
            np.save(staging / f"{name}.npy", np.concatenate(parts, axis=0), allow_pickle=False)
        meta = {"source": source, "num_points": offsets[-1], "objects": objects,
                "annotation_offsets": offsets, "remapped": remapped, "class_names": CLASSES,
                "point_index_definition": "[annotation_offsets[i], annotation_offsets[i+1]) maps to objects[i].txt; local row = raw_point_index - annotation_offsets[i]",
                "cache_sha256": {f"{name}.npy": _sha256(staging / f"{name}.npy") for name in arrays}}
        # Detect source changes between provenance capture and parsing.
        _, checked, _ = annotation_source(root, room_id, allow_known_repairs=allow_known_repairs)
        if checked != source:
            raise ValueError(f"Annotation changed during preparation: {room_id}")
        (staging / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return target
