"""Validate explicit S3DIS room splits without loading the training runtime."""
import json
from pathlib import Path
import re

CLASS_NAMES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
               "table", "chair", "sofa", "bookcase", "board", "clutter"]
_ROOM_ID = re.compile(r"Area_[1-6]/[A-Za-z0-9][A-Za-z0-9_-]*")


def _room_list(value, name, *, allow_empty=False):
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "" if allow_empty else "nonempty "
        raise ValueError(f"Split {name} must be a {qualifier}list of room IDs")
    if any(not isinstance(room, str) or _ROOM_ID.fullmatch(room) is None for room in value):
        raise ValueError(f"Split {name} must contain explicit Area_1..Area_6/room_name IDs")
    if len(set(value)) != len(value):
        raise ValueError(f"Split {name} must not contain duplicate rooms")
    return list(value)


def load_split(path, *, require_class_names=False):
    """Return validated train_pool, val, test, and distill_train room lists.

    The legacy train name is accepted for train_pool. Distillation defaults to
    the full training pool; an explicit subset changes only that stage. Class
    order is checked whenever supplied.
    """
    manifest = json.loads(Path(path).read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Split manifest must be a JSON object")
    train = _room_list(manifest.get("train_pool", manifest.get("train")), "train_pool")
    if "train_pool" in manifest and "train" in manifest:
        legacy_train = _room_list(manifest["train"], "train")
        if set(legacy_train) != set(train):
            raise ValueError("Split train and train_pool room lists differ")
    val = _room_list(manifest.get("val"), "val")
    test = _room_list(manifest.get("test", []), "test", allow_empty=True)
    distill = _room_list(manifest.get("distill_train", train), "distill_train")
    if set(train) & (set(val) | set(test)) or set(val) & set(test):
        raise ValueError("Training, validation, and test room splits overlap")
    if not set(distill) <= set(train):
        raise ValueError("Split distill_train must be a subset of train_pool")
    if "class_names" not in manifest:
        if require_class_names:
            raise ValueError("Split class_names is required")
    elif manifest["class_names"] != CLASS_NAMES:
        raise ValueError("Split class_names must use the fixed S3DIS class order")
    return dict(train_pool=train, val=val, test=test, distill_train=distill)
