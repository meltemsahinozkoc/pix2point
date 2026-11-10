"""Validate S3DIS room splits without loading the training runtime."""
import hashlib
import json
from pathlib import Path
import re

CLASS_NAMES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
               "table", "chair", "sofa", "bookcase", "board", "clutter"]
AREA_COUNTS = {1: 44, 2: 40, 3: 23, 4: 49, 5: 68, 6: 48}
PROTOCOL_NAME = "s3dis-area-holdout"
_ROOM_ID = re.compile(r"Area_[1-6]/[A-Za-z0-9][A-Za-z0-9_-]*")

# Exact IDs from the verified fulltrain-20261030 split union (272 unique rooms).
# Source JSON SHA256: 57022e1354ddc83073865d8aaa38b0bcf49e8222f637243a094fca79a952e883
S3DIS_ROOMS = ('Area_1/WC_1', 'Area_1/conferenceRoom_1', 'Area_1/conferenceRoom_2', 'Area_1/copyRoom_1',
 'Area_1/hallway_1', 'Area_1/hallway_2', 'Area_1/hallway_3', 'Area_1/hallway_4', 'Area_1/hallway_5',
 'Area_1/hallway_6', 'Area_1/hallway_7', 'Area_1/hallway_8', 'Area_1/office_1', 'Area_1/office_10',
 'Area_1/office_11', 'Area_1/office_12', 'Area_1/office_13', 'Area_1/office_14', 'Area_1/office_15',
 'Area_1/office_16', 'Area_1/office_17', 'Area_1/office_18', 'Area_1/office_19', 'Area_1/office_2',
 'Area_1/office_20', 'Area_1/office_21', 'Area_1/office_22', 'Area_1/office_23', 'Area_1/office_24',
 'Area_1/office_25', 'Area_1/office_26', 'Area_1/office_27', 'Area_1/office_28', 'Area_1/office_29',
 'Area_1/office_3', 'Area_1/office_30', 'Area_1/office_31', 'Area_1/office_4', 'Area_1/office_5',
 'Area_1/office_6', 'Area_1/office_7', 'Area_1/office_8', 'Area_1/office_9', 'Area_1/pantry_1',
 'Area_2/WC_1', 'Area_2/WC_2', 'Area_2/auditorium_1', 'Area_2/auditorium_2',
 'Area_2/conferenceRoom_1', 'Area_2/hallway_1', 'Area_2/hallway_10', 'Area_2/hallway_11',
 'Area_2/hallway_12', 'Area_2/hallway_2', 'Area_2/hallway_3', 'Area_2/hallway_4',
 'Area_2/hallway_5', 'Area_2/hallway_6', 'Area_2/hallway_7', 'Area_2/hallway_8', 'Area_2/hallway_9',
 'Area_2/office_1', 'Area_2/office_10', 'Area_2/office_11', 'Area_2/office_12', 'Area_2/office_13',
 'Area_2/office_14', 'Area_2/office_2', 'Area_2/office_3', 'Area_2/office_4', 'Area_2/office_5',
 'Area_2/office_6', 'Area_2/office_7', 'Area_2/office_8', 'Area_2/office_9', 'Area_2/storage_1',
 'Area_2/storage_2', 'Area_2/storage_3', 'Area_2/storage_4', 'Area_2/storage_5', 'Area_2/storage_6',
 'Area_2/storage_7', 'Area_2/storage_8', 'Area_2/storage_9', 'Area_3/WC_1', 'Area_3/WC_2',
 'Area_3/conferenceRoom_1', 'Area_3/hallway_1', 'Area_3/hallway_2', 'Area_3/hallway_3',
 'Area_3/hallway_4', 'Area_3/hallway_5', 'Area_3/hallway_6', 'Area_3/lounge_1', 'Area_3/lounge_2',
 'Area_3/office_1', 'Area_3/office_10', 'Area_3/office_2', 'Area_3/office_3', 'Area_3/office_4',
 'Area_3/office_5', 'Area_3/office_6', 'Area_3/office_7', 'Area_3/office_8', 'Area_3/office_9',
 'Area_3/storage_1', 'Area_3/storage_2', 'Area_4/WC_1', 'Area_4/WC_2', 'Area_4/WC_3', 'Area_4/WC_4',
 'Area_4/conferenceRoom_1', 'Area_4/conferenceRoom_2', 'Area_4/conferenceRoom_3',
 'Area_4/hallway_1', 'Area_4/hallway_10', 'Area_4/hallway_11', 'Area_4/hallway_12',
 'Area_4/hallway_13', 'Area_4/hallway_14', 'Area_4/hallway_2', 'Area_4/hallway_3',
 'Area_4/hallway_4', 'Area_4/hallway_5', 'Area_4/hallway_6', 'Area_4/hallway_7', 'Area_4/hallway_8',
 'Area_4/hallway_9', 'Area_4/lobby_1', 'Area_4/lobby_2', 'Area_4/office_1', 'Area_4/office_10',
 'Area_4/office_11', 'Area_4/office_12', 'Area_4/office_13', 'Area_4/office_14', 'Area_4/office_15',
 'Area_4/office_16', 'Area_4/office_17', 'Area_4/office_18', 'Area_4/office_19', 'Area_4/office_2',
 'Area_4/office_20', 'Area_4/office_21', 'Area_4/office_22', 'Area_4/office_3', 'Area_4/office_4',
 'Area_4/office_5', 'Area_4/office_6', 'Area_4/office_7', 'Area_4/office_8', 'Area_4/office_9',
 'Area_4/storage_1', 'Area_4/storage_2', 'Area_4/storage_3', 'Area_4/storage_4', 'Area_5/WC_1',
 'Area_5/WC_2', 'Area_5/conferenceRoom_1', 'Area_5/conferenceRoom_2', 'Area_5/conferenceRoom_3',
 'Area_5/hallway_1', 'Area_5/hallway_10', 'Area_5/hallway_11', 'Area_5/hallway_12',
 'Area_5/hallway_13', 'Area_5/hallway_14', 'Area_5/hallway_15', 'Area_5/hallway_2',
 'Area_5/hallway_3', 'Area_5/hallway_4', 'Area_5/hallway_5', 'Area_5/hallway_6', 'Area_5/hallway_7',
 'Area_5/hallway_8', 'Area_5/hallway_9', 'Area_5/lobby_1', 'Area_5/office_1', 'Area_5/office_10',
 'Area_5/office_11', 'Area_5/office_12', 'Area_5/office_13', 'Area_5/office_14', 'Area_5/office_15',
 'Area_5/office_16', 'Area_5/office_17', 'Area_5/office_18', 'Area_5/office_19', 'Area_5/office_2',
 'Area_5/office_20', 'Area_5/office_21', 'Area_5/office_22', 'Area_5/office_23', 'Area_5/office_24',
 'Area_5/office_25', 'Area_5/office_26', 'Area_5/office_27', 'Area_5/office_28', 'Area_5/office_29',
 'Area_5/office_3', 'Area_5/office_30', 'Area_5/office_31', 'Area_5/office_32', 'Area_5/office_33',
 'Area_5/office_34', 'Area_5/office_35', 'Area_5/office_36', 'Area_5/office_37', 'Area_5/office_38',
 'Area_5/office_39', 'Area_5/office_4', 'Area_5/office_40', 'Area_5/office_41', 'Area_5/office_42',
 'Area_5/office_5', 'Area_5/office_6', 'Area_5/office_7', 'Area_5/office_8', 'Area_5/office_9',
 'Area_5/pantry_1', 'Area_5/storage_1', 'Area_5/storage_2', 'Area_5/storage_3', 'Area_5/storage_4',
 'Area_6/conferenceRoom_1', 'Area_6/copyRoom_1', 'Area_6/hallway_1', 'Area_6/hallway_2',
 'Area_6/hallway_3', 'Area_6/hallway_4', 'Area_6/hallway_5', 'Area_6/hallway_6', 'Area_6/lounge_1',
 'Area_6/office_1', 'Area_6/office_10', 'Area_6/office_11', 'Area_6/office_12', 'Area_6/office_13',
 'Area_6/office_14', 'Area_6/office_15', 'Area_6/office_16', 'Area_6/office_17', 'Area_6/office_18',
 'Area_6/office_19', 'Area_6/office_2', 'Area_6/office_20', 'Area_6/office_21', 'Area_6/office_22',
 'Area_6/office_23', 'Area_6/office_24', 'Area_6/office_25', 'Area_6/office_26', 'Area_6/office_27',
 'Area_6/office_28', 'Area_6/office_29', 'Area_6/office_3', 'Area_6/office_30', 'Area_6/office_31',
 'Area_6/office_32', 'Area_6/office_33', 'Area_6/office_34', 'Area_6/office_35', 'Area_6/office_36',
 'Area_6/office_37', 'Area_6/office_4', 'Area_6/office_5', 'Area_6/office_6', 'Area_6/office_7',
 'Area_6/office_8', 'Area_6/office_9', 'Area_6/openspace_1', 'Area_6/pantry_1')


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


S3DIS_INVENTORY_SHA256 = object_sha256(S3DIS_ROOMS)


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _room_list(value, name, *, allow_empty=False):
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "" if allow_empty else "nonempty "
        raise ValueError(f"Split {name} must be a {qualifier}list of room IDs")
    if any(not isinstance(room, str) or _ROOM_ID.fullmatch(room) is None for room in value):
        raise ValueError(f"Split {name} must contain explicit Area_1..Area_6/room_name IDs")
    if len(set(value)) != len(value):
        raise ValueError(f"Split {name} must not contain duplicate rooms")
    return list(value)


def select_labeled_rooms(train_pool, label_percent=100, subset_seed=0):
    """Choose a reproducible room subset independently of the training seed."""
    train = _room_list(train_pool, "train_pool")
    if type(label_percent) is not int or label_percent not in (25, 100):
        raise ValueError("label_percent must be 25 or 100")
    if type(subset_seed) is not int or subset_seed < 0:
        raise ValueError("subset_seed must be a nonnegative integer")
    ranked = sorted(train, key=lambda room: (object_sha256([subset_seed, room]), room))
    return sorted(ranked[:(len(train) * label_percent + 99) // 100])


def validate_room_inventory(room_ids, *, areas=None):
    """Require the exact canonical room set for all areas or an explicit subset."""
    if not isinstance(room_ids, (list, tuple)):
        raise ValueError("Room inventory must be a list or tuple")
    rooms = _room_list(list(room_ids), "inventory")
    if areas is None:
        selected = list(AREA_COUNTS)
    else:
        selected = list(areas)
        if (not selected or any(type(area) is not int or area not in AREA_COUNTS for area in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("Inventory areas must be distinct integers from 1 to 6")
    expected = {room for room in S3DIS_ROOMS if int(room[5]) in selected}
    actual = set(rooms)
    if actual != expected:
        raise ValueError(f"Room inventory differs: missing={sorted(expected - actual)}, "
                         f"unexpected={sorted(actual - expected)}")
    return tuple(sorted(rooms))


def validate_source_rooms(records, *, areas=None):
    """Validate path-free expected point counts and source metadata identities."""
    if not isinstance(records, dict):
        raise ValueError("source_rooms must map room IDs to source records")
    validate_room_inventory(list(records), areas=areas)
    for room, record in records.items():
        if (not isinstance(record, dict) or set(record) != {"num_points", "metadata_sha256", "cache_sha256"}
                or type(record["num_points"]) is not int or not 0 < record["num_points"] <= 2 ** 31 - 1
                or not _valid_digest(record["metadata_sha256"])):
            raise ValueError(f"Invalid source identity or point count for {room}")
        hashes = record["cache_sha256"]
        if (not isinstance(hashes, dict) or set(hashes) != {"xyz.npy", "rgb.npy", "labels.npy", "instance.npy"}
                or not all(_valid_digest(value) for value in hashes.values())):
            raise ValueError(f"Invalid portable source array identity for {room}")
    return records


def source_inventory_sha256(records):
    """Hash content/count identity without machine-specific metadata paths."""
    return object_sha256({room: dict(num_points=row["num_points"], cache_sha256=row["cache_sha256"])
                          for room, row in records.items()})


def validate_protocol_marker(protocol):
    if (not isinstance(protocol, dict) or protocol.get("name") != PROTOCOL_NAME
            or type(protocol.get("version")) is not int or protocol["version"] != 2
            or type(protocol.get("test_area")) is not int or protocol["test_area"] not in AREA_COUNTS):
        raise ValueError("Unsupported S3DIS area-holdout protocol")
    if protocol.get("inventory_sha256") != S3DIS_INVENTORY_SHA256:
        raise ValueError("Protocol canonical room inventory identity differs")
    for field in ("source_inventory_sha256", "teacher_inventory_sha256", "teacher_index_sha256"):
        if not _valid_digest(protocol.get(field)):
            raise ValueError(f"Protocol {field} must be a SHA256 digest")
    budget = protocol.get("label_budget")
    if (not isinstance(budget, dict) or set(budget) != {"percent", "seed"}
            or type(budget["percent"]) is not int or budget["percent"] not in (25, 100)
            or type(budget["seed"]) is not int or budget["seed"] < 0):
        raise ValueError("Protocol label_budget requires percent 25 or 100 and a nonnegative seed")
    if not isinstance(protocol.get("teacher_policy"), dict) or not protocol["teacher_policy"]:
        raise ValueError("Protocol teacher_policy is required")
    return protocol


def _validate_area_holdout(manifest, train, val, test, distill, labeled):
    protocol = validate_protocol_marker(manifest["protocol"])
    area = protocol["test_area"]
    validate_room_inventory(val, areas=[area])
    validate_room_inventory(test, areas=[area])
    validate_room_inventory(train, areas=[other for other in AREA_COUNTS if other != area])
    budget = protocol["label_budget"]
    if ("labeled_train" not in manifest
            or set(labeled) != set(select_labeled_rooms(train, budget["percent"], budget["seed"]))):
        raise ValueError("Protocol labeled_train differs from the deterministic label budget")
    source_rooms = validate_source_rooms(manifest.get("source_rooms"))
    if protocol["source_inventory_sha256"] != source_inventory_sha256(source_rooms):
        raise ValueError("Protocol source inventory identity differs")
    exclusions = manifest.get("distill_exclusions")
    if not isinstance(exclusions, list):
        raise ValueError("Protocol must record distill_exclusions explicitly")
    excluded = []
    for row in exclusions:
        if (not isinstance(row, dict) or set(row) != {"room_id", "reason"}
                or row["reason"] != "NO_REGISTERED_VIEWS"):
            raise ValueError("Distillation exclusions must declare NO_REGISTERED_VIEWS")
        excluded.append(row["room_id"])
    _room_list(excluded, "distill_exclusions", allow_empty=True)
    if set(excluded) != set(train) - set(distill):
        raise ValueError("Every excluded training room needs an explicit no-view reason")


def validate_split(manifest, *, require_class_names=False):
    """Validate every group, including the supervised label subset."""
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
    labeled = _room_list(manifest.get("labeled_train", train), "labeled_train")
    if set(train) & (set(val) | set(test)):
        raise ValueError("Training, validation, and test room splits overlap")
    if not set(distill) <= set(train):
        raise ValueError("Split distill_train must be a subset of train_pool")
    if not set(labeled) <= set(train):
        raise ValueError("Split labeled_train must be a subset of train_pool")
    if "protocol" in manifest:
        _validate_area_holdout(manifest, train, val, test, distill, labeled)
        require_class_names = True
    elif set(val) & set(test):
        raise ValueError("Training, validation, and test room splits overlap")
    if "class_names" not in manifest:
        if require_class_names:
            raise ValueError("Split class_names is required")
    elif manifest["class_names"] != CLASS_NAMES:
        raise ValueError("Split class_names must use the fixed S3DIS class order")
    return dict(train_pool=train, val=val, test=test, distill_train=distill, labeled_train=labeled)


def load_split(path, *, require_class_names=False):
    """Load custom disjoint splits or a complete declared area-holdout fold."""
    return validate_split(json.loads(Path(path).read_text()), require_class_names=require_class_names)


def room_hash(rooms):
    return hashlib.sha256(("\n".join(sorted(rooms)) + "\n").encode()).hexdigest()
