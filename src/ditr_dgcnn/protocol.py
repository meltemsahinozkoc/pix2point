"""Create complete S3DIS area folds and aggregate finished full-point reports."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .splits import (
    AREA_COUNTS, CLASS_NAMES, PROTOCOL_NAME, S3DIS_INVENTORY_SHA256, S3DIS_ROOMS,
    _valid_digest, object_sha256, source_inventory_sha256, validate_protocol_marker, validate_room_inventory,
    select_labeled_rooms, validate_source_rooms, validate_split,
)

_SOURCE_ARRAYS = {"xyz.npy", "rgb.npy", "labels.npy", "instance.npy"}
_TARGET_ARRAYS = ("teacher_features.npy", "point_ids.npy", "valid_mask.npy", "view_counts.npy")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _publish(path, value):
    """Reuse identical output; never replace a different existing artifact."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise FileExistsError(f"Existing output differs; preserved {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def teacher_policy(metadata):
    """Read the portable extraction policy from explicit cache evidence."""
    config, teacher = metadata.get("config"), metadata.get("teacher")
    if not isinstance(config, dict) or not isinstance(teacher, dict):
        raise ValueError("Teacher policy requires config and teacher metadata")
    fields = ("model_repo", "model_name", "image_size", "patch_size", "feature_dim",
              "depth_scale", "depth_tolerance_m", "aggregation", "storage_dtype")
    if any(field not in config for field in fields):
        raise ValueError("Teacher policy config evidence is incomplete")
    policy = {field: config[field] for field in fields}
    for field in ("model_repo", "model_name", "aggregation", "storage_dtype"):
        if not isinstance(policy[field], str) or not policy[field].strip():
            raise ValueError(f"Teacher policy {field} must be nonempty")
    for field in ("image_size", "patch_size", "feature_dim"):
        if type(policy[field]) is not int or policy[field] < 1:
            raise ValueError(f"Teacher policy {field} must be a positive integer")
    if policy["image_size"] % policy["patch_size"] or policy["feature_dim"] != 384:
        raise ValueError("Teacher policy requires a patch-aligned image and 384 features")
    for field in ("depth_scale", "depth_tolerance_m"):
        value = policy[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Teacher policy {field} must be positive and finite")
        policy[field] = float(value)
    if teacher.get("requires_grad") is not False or teacher.get("eval_mode") is not True:
        raise ValueError("Teacher policy requires a frozen teacher in eval mode")
    expected = dict(model=config["model_name"], repository=config["model_repo"],
                    input_size=[config["image_size"]] * 2, patch_size=config["patch_size"],
                    feature_dim=config["feature_dim"])
    if (any(teacher.get(field) != value for field, value in expected.items())
            or metadata.get("feature_dim") != config["feature_dim"]):
        raise ValueError("Teacher metadata and config policy disagree")
    if not _valid_digest(teacher.get("checkpoint_sha256")):
        raise ValueError("Teacher policy requires checkpoint_sha256 evidence")
    policy["checkpoint_sha256"] = teacher["checkpoint_sha256"]
    normalization = teacher.get("normalization")
    if not isinstance(normalization, dict) or set(normalization) != {"mean", "std"}:
        raise ValueError("Teacher policy requires normalization evidence")
    for field, values in normalization.items():
        if (not isinstance(values, list) or len(values) != 3
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       or (field == "std" and value <= 0) for value in values)):
            raise ValueError("Teacher policy normalization must contain finite RGB mean/std")
    policy["normalization"] = {field: list(map(float, values)) for field, values in normalization.items()}
    for field in ("image_transform", "pixel_to_feature"):
        if not isinstance(teacher.get(field), str) or not teacher[field].strip():
            raise ValueError(f"Teacher policy requires {field} evidence")
        policy[field] = teacher[field]
    return policy


def pretraining_sha256(manifest):
    """Bind pretraining data and teacher identity independently of label selection."""
    groups = validate_split(manifest)
    identity = {field: sorted(groups[field]) for field in ("train_pool", "distill_train")}
    if "protocol" in manifest:
        identity["protocol"] = {field: manifest["protocol"][field] for field in
            ("name", "version", "test_area", "inventory_sha256", "source_inventory_sha256",
             "teacher_inventory_sha256", "teacher_policy")}
    return object_sha256(identity)


def _source_inventory(source_root):
    root = Path(source_root).expanduser().resolve()
    base = root / "rooms" if (root / "rooms").is_dir() else root
    rooms = [f"{area.name}/{room.name}" for area in base.iterdir()
             if area.is_dir() and area.name.startswith("Area_")
             for room in area.iterdir() if room.is_dir()]
    validate_room_inventory(rooms)
    records = {}
    for room in S3DIS_ROOMS:
        metadata, digest = _read_json(base / room / "metadata.json")
        if (not isinstance(metadata, dict) or not isinstance(metadata.get("source"), dict)
                or metadata["source"].get("room_id") != room
                or metadata.get("class_names", CLASS_NAMES) != CLASS_NAMES):
            raise ValueError(f"Source room identity or class order differs: {room}")
        hashes = metadata.get("cache_sha256")
        if (not isinstance(hashes, dict) or set(hashes) != _SOURCE_ARRAYS
                or not all(_valid_digest(value) for value in hashes.values())):
            raise ValueError(f"Source room array hashes are missing: {room}")
        for name in _SOURCE_ARRAYS:
            if not (base / room / name).is_file():
                raise FileNotFoundError(base / room / name)
        records[room] = dict(num_points=metadata.get("num_points"), metadata_sha256=digest, cache_sha256=hashes)
    return validate_source_rooms(records)


def normalize_cache_areas(areas=None):
    """Canonical area selection; absent selection preserves the full cache."""
    if areas is None:
        return list(AREA_COUNTS)
    if (not isinstance(areas, (list, tuple)) or not areas
            or any(type(area) is not int or area not in AREA_COUNTS for area in areas)
            or len(set(areas)) != len(areas)):
        raise ValueError("Cache areas must be distinct integers from 1 to 6")
    return sorted(areas)


def validate_teacher_scope(index, required_rooms=()):
    """Require complete inventory and distinguish unrequested rooms from no views."""
    areas = normalize_cache_areas(index.get("requested_areas"))
    rows = index.get("rooms")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Teacher index must contain room records")
    validate_room_inventory([row.get("room_id") for row in rows])
    required = set(required_rooms)
    for row in rows:
        room, status = row["room_id"], row.get("status")
        if int(room[5]) in areas:
            if status not in ("VERIFIED", "NO_REGISTERED_VIEWS"):
                raise ValueError(f"Requested teacher room is missing or unverified: {room}")
        else:
            if (status != "NOT_REQUESTED" or type(row.get("num_views")) is not int or row["num_views"] < 0
                    or type(row.get("valid_points")) is not int or row["valid_points"] != 0
                    or row.get("root") is not None or row.get("metadata_sha256") is not None
                    or row.get("verification_sha256") is not None
                    or not isinstance(row.get("reason"), str) or not row["reason"].strip()):
                raise ValueError(f"Invalid NOT_REQUESTED teacher record: {room}")
            if room in required:
                raise ValueError(f"Training room was NOT_REQUESTED: {room}")
    return areas


def verify_cohort_index(path, manifest, seal_name="the sealed protocol"):
    """Compare BOTH training partitions with the original index bytes."""
    index, digest = _read_json(path)
    if digest != manifest["protocol"]["teacher_index_sha256"]:
        raise ValueError(f"Teacher index differs from {seal_name}")
    if not isinstance(index, dict) or index.get("schema_version") != 1 or index.get("complete") is not True:
        raise ValueError("Teacher index must be a complete schema-1 room inventory")
    train = set(manifest["train_pool"])
    validate_teacher_scope(index, train)
    verified = {row["room_id"] for row in index["rooms"]
                if row["status"] == "VERIFIED" and row["room_id"] in train}
    if verified != set(manifest["distill_train"]):
        raise ValueError("Pretraining membership differs from the sealed teacher index")
    return index


def _teacher_inventory(index_path, sources, required_rooms=()):
    index_path = Path(index_path).expanduser().resolve()
    index, digest = _read_json(index_path)
    if (not isinstance(index, dict) or type(index.get("schema_version")) is not int or index["schema_version"] != 1
            or index.get("complete") is not True or not isinstance(index.get("rooms"), list)):
        raise ValueError("Teacher index must be a complete schema-1 room inventory")
    rows = index["rooms"]
    if any(not isinstance(row, dict) or not isinstance(row.get("room_id"), str) for row in rows):
        raise ValueError("Invalid teacher index room record")
    validate_teacher_scope(index, required_rooms)
    records = {row["room_id"]: row for row in rows}
    portable = {}
    for room, row in records.items():
        source = sources[room]
        if (row.get("source_metadata_sha256") != source["metadata_sha256"]
                or type(row.get("num_points")) is not int or row["num_points"] != source["num_points"]):
            raise ValueError(f"Teacher index source identity differs: {room}")
        if row.get("status") == "NOT_REQUESTED":
            portable[room] = dict(status="NOT_REQUESTED")
            continue
        if row.get("status") == "NO_REGISTERED_VIEWS":
            if (type(row.get("num_views")) is not int or row["num_views"] != 0
                    or type(row.get("valid_points")) is not int or row["valid_points"] != 0
                    or row.get("root") is not None
                    or not isinstance(row.get("reason"), str) or not row["reason"].strip()):
                raise ValueError(f"Invalid no-view teacher record: {room}")
            portable[room] = dict(status="NO_REGISTERED_VIEWS")
            continue
        if row.get("status") != "VERIFIED":
            raise ValueError(f"Teacher record is missing, unknown, or unverified: {room}")
        if not isinstance(row.get("root"), str) or not row["root"]:
            raise ValueError(f"Teacher cache root is missing: {room}")
        root = Path(row["root"]).expanduser()
        root = root if root.is_absolute() else index_path.parent / root
        metadata, metadata_hash = _read_json(root / "metadata.json")
        verification, verification_hash = _read_json(root / "verification.json")
        if (row.get("metadata_sha256") != metadata_hash
                or row.get("verification_sha256") != verification_hash):
            raise ValueError(f"Teacher index artifact identity differs: {room}")
        if (not isinstance(metadata, dict) or not isinstance(verification, dict)
                or metadata.get("room_id") != room or verification.get("room_id") != room
                or metadata.get("source_metadata_sha256") != source["metadata_sha256"]
                or metadata.get("source_room_sha256") != source["cache_sha256"]
                or metadata.get("num_points") != source["num_points"]
                or verification.get("num_points") != source["num_points"]
                or verification.get("status") != "PASS" or verification.get("counts_match") is not True
                or verification.get("metadata_sha256") != metadata_hash):
            raise ValueError(f"Teacher verification does not match source: {room}")
        valid = row.get("valid_points")
        views = row.get("num_views")
        if (type(valid) is not int or not 0 < valid <= source["num_points"]
                or metadata.get("valid_points") != valid or verification.get("valid_points") != valid
                or type(views) is not int or views < 1
                or metadata.get("num_views") != views or verification.get("num_views") != views):
            raise ValueError(f"Teacher point or view counts differ: {room}")
        for name in _TARGET_ARRAYS:
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
        artifacts = metadata.get("artifact_sha256")
        if (metadata.get("feature_dim") != 384 or not isinstance(artifacts, dict)
                or set(artifacts) != set(_TARGET_ARRAYS)
                or not all(_valid_digest(value) for value in artifacts.values())):
            raise ValueError(f"Teacher target artifact identity is missing: {room}")
        portable[room] = dict(status="VERIFIED", feature_dim=384, artifact_sha256=artifacts,
                              teacher_policy=teacher_policy(metadata))
    return digest, portable


def create_protocol(source_root, teacher_index, *, test_area=5, label_percent=100, subset_seed=0, output=None):
    """Seal metadata/verification receipts; runtime readers recheck array bytes."""
    if type(test_area) is not int or test_area not in AREA_COUNTS:
        raise ValueError("test_area must be an integer from 1 to 6")
    heldout = [room for room in S3DIS_ROOMS if room.startswith(f"Area_{test_area}/")]
    train = [room for room in S3DIS_ROOMS if room not in heldout]
    labeled = select_labeled_rooms(train, label_percent, subset_seed)
    sources = _source_inventory(source_root)
    teacher_digest, portable = _teacher_inventory(teacher_index, sources, train)
    distill = [room for room in train if portable[room]["status"] == "VERIFIED"]
    if not distill:
        raise ValueError("No selected training room has verified teacher targets")
    policy = portable[distill[0]]["teacher_policy"]
    if any(portable[room]["teacher_policy"] != policy for room in distill):
        raise ValueError("Selected training rooms have different teacher policies")
    exclusions = [dict(room_id=room, reason="NO_REGISTERED_VIEWS") for room in train if room not in distill]
    manifest = dict(
        schema_version=1, class_names=list(CLASS_NAMES), train_pool=train, labeled_train=labeled, val=heldout,
        test=list(heldout), distill_train=distill, distill_exclusions=exclusions,
        source_rooms=sources,
        protocol=dict(name=PROTOCOL_NAME, version=2, test_area=test_area,
                      label_budget=dict(percent=label_percent, seed=subset_seed), teacher_policy=policy,
                      inventory_sha256=S3DIS_INVENTORY_SHA256,
                      source_inventory_sha256=source_inventory_sha256(sources),
                      teacher_inventory_sha256=object_sha256(portable), teacher_index_sha256=teacher_digest),
    )
    validate_split(manifest, require_class_names=True)
    if output is not None:
        _publish(output, manifest)
    return manifest


def evaluation_policy(seed, max_points, block_size=1.5):
    """Identify the resolved deterministic, full-point evaluation fragments."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Evaluation seed must be a nonnegative integer")
    if type(max_points) is not int or max_points < 1:
        raise ValueError("Evaluation max_points must be a positive integer")
    if type(block_size) not in (int, float) or not math.isfinite(block_size) or block_size <= 0:
        raise ValueError("Evaluation block_size must be positive and finite")
    return dict(seed=seed, max_points=max_points, block_size=float(block_size),
                fragmentation="xy-cell-shuffle-chunks-v1", selection="all-original-points")


def validate_evaluation_context(context):
    if not isinstance(context, dict) or context.get("method") not in ("finetune", "scratch"):
        raise ValueError("Area-holdout evaluation requires a verified finetune or scratch context")
    fields = ("training_config_sha256", "training_split_sha256", "checkpoint_sha256")
    if any(not _valid_digest(context.get(field)) for field in fields):
        raise ValueError("Evaluation context requires training config, split, and checkpoint SHA256")
    policy = context.get("evaluation_policy")
    if (not isinstance(policy, dict)
            or policy != evaluation_policy(policy.get("seed"), policy.get("max_points"), policy.get("block_size"))
            or context.get("evaluation_config_sha256") != object_sha256(policy)):
        raise ValueError("Evaluation policy or config SHA256 differs")
    return dict(method=context["method"], **{field: context[field] for field in fields},
                evaluation_policy=policy, evaluation_config_sha256=context["evaluation_config_sha256"])


def _confusion_metrics(matrix):
    classes = len(CLASS_NAMES)
    target = [sum(row) for row in matrix]
    predicted = [sum(row[i] for row in matrix) for i in range(classes)]
    tp = [matrix[i][i] for i in range(classes)]
    union = [target[i] + predicted[i] - tp[i] for i in range(classes)]
    iou = [tp[i] / union[i] if union[i] else 0.0 for i in range(classes)]
    accuracy = [tp[i] / target[i] if target[i] else 0.0 for i in range(classes)]
    present = [value for value, count in zip(iou, union) if count]
    return dict(miou_13=sum(iou) / classes, miou_present=sum(present) / len(present),
                macc_13=sum(accuracy) / classes, overall_accuracy=sum(tp) / sum(target),
                per_class_iou=dict(zip(CLASS_NAMES, iou)),
                absent_union_classes=[name for name, count in zip(CLASS_NAMES, union) if not count])


def _checked_report(report):
    if (not isinstance(report, dict) or type(report.get("schema_version")) is not int or report["schema_version"] != 1
            or report.get("status") != "PASS" or report.get("scope") != "full rooms"
            or report.get("metric_scale") != "fraction 0..1" or report.get("class_names") != CLASS_NAMES):
        raise ValueError("Aggregation requires complete area-holdout reports with the fixed class order")
    protocol = validate_protocol_marker(report.get("protocol"))
    area = protocol["test_area"]
    context = validate_evaluation_context(report.get("evaluation_context"))
    if (report.get("split_sha256") != context["training_split_sha256"]
            or report.get("evaluation_split") not in ("val", "test")):
        raise ValueError("Evaluation split identity differs from checkpoint training")
    sources = validate_source_rooms(report.get("source_rooms"), areas=[area])
    rows = report.get("rooms")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Fold room coverage records are missing")
    validate_room_inventory([row.get("room_id") for row in rows], areas=[area])
    for row in rows:
        expected = sources[row["room_id"]]["num_points"]
        if (type(row.get("points")) is not int or row["points"] != expected
                or type(row.get("evaluated_points")) is not int or row["evaluated_points"] != expected
                or isinstance(row.get("coverage"), bool) or row.get("coverage") != 1.0):
            raise ValueError(f"Incomplete expected point coverage: {row['room_id']}")
    matrix = report.get("confusion_matrix")
    classes = len(CLASS_NAMES)
    if (not isinstance(matrix, list) or len(matrix) != classes
            or any(not isinstance(row, list) or len(row) != classes for row in matrix)
            or any(type(count) is not int or count < 0 for row in matrix for count in row)):
        raise ValueError("Confusion matrix must contain nonnegative integer counts in 13x13 class order")
    points = sum(source["num_points"] for source in sources.values())
    if type(report.get("evaluated_points")) is not int or report["evaluated_points"] != points:
        raise ValueError("Fold evaluated point total differs from sealed source counts")
    if sum(map(sum, matrix)) != points:
        raise ValueError("Confusion counts do not cover all expected points")
    return protocol, context, sources, matrix


def aggregate_metrics(metric_paths, *, output=None):
    """Pool exactly six validated folds; no training or checkpoint selection."""
    paths = [Path(path).expanduser().resolve() for path in metric_paths]
    if len(paths) != 6 or len(set(paths)) != 6:
        raise ValueError("Aggregation requires exactly six distinct metric files")
    folds, sources, matrices, shared = {}, {}, [], None
    for path in paths:
        report, digest = _read_json(path)
        protocol, context, fold_sources, matrix = _checked_report(report)
        area = protocol["test_area"]
        if area in folds:
            raise ValueError(f"Duplicate held-out fold: Area_{area}")
        identity = {key: protocol[key] for key in ("name", "version", "inventory_sha256",
                    "source_inventory_sha256", "teacher_inventory_sha256", "teacher_policy", "label_budget")}
        identity.update(method=context["method"], training_config_sha256=context["training_config_sha256"],
                        evaluation_config_sha256=context["evaluation_config_sha256"])
        if shared is not None and identity != shared:
            raise ValueError("Fold protocol, label budget, method, training or evaluation config identity differs")
        shared = identity
        sources.update(fold_sources)
        matrices.append(matrix)
        folds[area] = dict(test_area=area, metrics=str(path), metrics_sha256=digest,
                           split_sha256=report["split_sha256"], checkpoint_sha256=context["checkpoint_sha256"],
                           teacher_index_sha256=protocol["teacher_index_sha256"],
                           evaluated_points=report["evaluated_points"], **_confusion_metrics(matrix))
    if set(folds) != set(AREA_COUNTS):
        raise ValueError("Aggregation requires held-out areas 1 through 6 exactly once")
    validate_source_rooms(sources)
    if source_inventory_sha256(sources) != shared["source_inventory_sha256"]:
        raise ValueError("Combined fold source identities differ from the sealed full inventory")
    classes = len(CLASS_NAMES)
    pooled = [[sum(matrix[i][j] for matrix in matrices) for j in range(classes)] for i in range(classes)]
    result = dict(
        schema_version=1, status="PASS", scope="six-fold full rooms", metric_scale="fraction 0..1",
        identity=shared, class_names=list(CLASS_NAMES), folds=[folds[area] for area in sorted(folds)],
        evaluated_points=sum(map(sum, pooled)), confusion_matrix=pooled,
        pooled_metrics=_confusion_metrics(pooled),
        mean_fold_metrics={key: sum(fold[key] for fold in folds.values()) / 6
                           for key in ("miou_13", "miou_present", "macc_13", "overall_accuracy")},
    )
    if output is not None:
        _publish(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Create one complete held-out-area split")
    create.add_argument("--test-area", type=int, default=5, choices=range(1, 7))
    create.add_argument("--label-percent", type=int, default=100, choices=(25, 100))
    create.add_argument("--subset-seed", type=int, default=0)
    create.add_argument("--source-root", required=True)
    create.add_argument("--teacher-index", required=True)
    create.add_argument("--output", required=True)
    aggregate = commands.add_parser("aggregate", help="Aggregate six finished full-point reports")
    aggregate.add_argument("--metrics", nargs="+", required=True)
    aggregate.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            result = create_protocol(args.source_root, args.teacher_index,
                                     test_area=args.test_area, label_percent=args.label_percent,
                                     subset_seed=args.subset_seed, output=args.output)
            summary = dict(output=args.output, test_area=args.test_area,
                           train_rooms=len(result["train_pool"]), heldout_rooms=len(result["test"]),
                           labeled_rooms=len(result["labeled_train"]), label_budget=result["protocol"]["label_budget"],
                           distill_rooms=len(result["distill_train"]),
                           excluded_rooms=len(result["distill_exclusions"]))
        else:
            result = aggregate_metrics(args.metrics, output=args.output)
            summary = dict(output=args.output, evaluated_points=result["evaluated_points"],
                           pooled_metrics=result["pooled_metrics"],
                           mean_fold_metrics=result["mean_fold_metrics"])
    except (ValueError, OSError) as error:
        parser.exit(2, f"ditr_dgcnn.protocol: {error}\n")
    print(json.dumps(summary, indent=2))
    return result


if __name__ == "__main__":
    main()
