"""Validate explicit S3DIS room splits without loading the training runtime."""
import json
import hashlib
import csv
import math
import random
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
    reference = manifest.get("protocol") == "s3dis_area5_reference"
    if set(train) & (set(val) | set(test)) or (set(val) & set(test) and not reference):
        raise ValueError("Training, validation, and test room splits overlap")
    if not set(distill) <= set(train):
        raise ValueError("Split distill_train must be a subset of train_pool")
    labeled = _room_list(manifest.get("labeled_train", train), "labeled_train")
    if not set(labeled) <= set(train):
        raise ValueError("Split labeled_train must be a subset of train_pool")
    if "pretrain_rooms" in manifest and set(_room_list(manifest["pretrain_rooms"], "pretrain_rooms")) != set(distill):
        raise ValueError("pretrain_rooms and distill_train differ")
    if reference:
        inventory = _room_list(manifest.get("inventory"), "inventory")
        benchmark = _room_list(manifest.get("benchmark_eval"), "benchmark_eval")
        expected_eval = {r for r in inventory if r.startswith("Area_5/")}
        expected_train = set(inventory) - expected_eval
        if set(train) != expected_train or any(r.startswith("Area_5/") for r in train):
            raise ValueError("Reference train_pool must be the complete non-Area-5 inventory")
        if set(val) != expected_eval or set(test) != expected_eval or set(benchmark) != expected_eval:
            raise ValueError("Reference val/test must alias the complete Area-5 benchmark_eval")
        provenance = manifest.get("provenance", {})
        if provenance.get("inventory_sha256") != room_hash(inventory):
            raise ValueError("Inventory hash mismatch")
        source = Path(provenance.get("inventory_source", ""))
        if not source.is_absolute():
            source = Path(__file__).resolve().parents[2] / source
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != provenance.get("source_sha256"):
            raise ValueError("Canonical inventory source hash mismatch")
        canonical = [row["area"] + "/" + row["room"] for row in csv.DictReader(source.open())]
        if set(canonical) != set(inventory):
            raise ValueError("Manifest omits or invents canonical inventory rooms")
        fraction = provenance.get("label_fraction")
        if fraction not in (0.25, 1.0):
            raise ValueError("Reference label_fraction must be 0.25 or 1.0")
        if labeled != labeled_subset(train, fraction, provenance.get("subset_seed")):
            raise ValueError("Labeled subset differs from the declared seed/rounding rule")
    if "class_names" not in manifest:
        if require_class_names:
            raise ValueError("Split class_names is required")
    elif manifest["class_names"] != CLASS_NAMES:
        raise ValueError("Split class_names must use the fixed S3DIS class order")
    result = dict(train_pool=train, val=val, test=test, distill_train=distill)
    # Preserve the legacy return schema for callers that compare it exactly.
    if reference or "labeled_train" in manifest:
        result.update(labeled_train=labeled)
    if reference:
        result.update(protocol=manifest["protocol"], protocol_version=manifest.get("protocol_version", 1), benchmark_eval=benchmark,
                      inventory=inventory, provenance=provenance)
    return result


def room_hash(rooms):
    return hashlib.sha256(("\n".join(sorted(rooms)) + "\n").encode()).hexdigest()


def labeled_subset(train_pool, fraction, seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("subset_seed must be a nonnegative integer")
    rooms = sorted(train_pool)
    if fraction not in (0.25, 1.0):
        raise ValueError("label_fraction must be 0.25 or 1.0")
    random.Random(seed).shuffle(rooms)
    return sorted(rooms[:math.ceil(len(rooms) * fraction)])
