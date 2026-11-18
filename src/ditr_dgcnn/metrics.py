"""Recompute explicit confusion-matrix metrics from official tester predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .protocol import evaluation_policy, sha256, validate_evaluation_context
from .splits import CLASS_NAMES, validate_room_inventory, validate_split


def _area_holdout_evidence(cfg, dataset, names, classes):
    split_path = getattr(dataset, "split_path", None)
    if split_path is None:
        return None
    raw = Path(split_path).read_bytes()
    manifest = json.loads(raw)
    if "protocol" not in manifest:
        return None
    validate_split(manifest, require_class_names=True)
    protocol = manifest["protocol"]
    if getattr(dataset, "split", None) not in ("val", "test"):
        raise ValueError("Area-holdout metrics require a validation or test dataset")
    validate_room_inventory(dataset.room_ids, areas=[protocol["test_area"]])
    if names != CLASS_NAMES or classes != len(CLASS_NAMES):
        raise ValueError("Area-holdout metrics require the fixed S3DIS class order")
    context = validate_evaluation_context(getattr(cfg, "evaluation_context", None))
    if cfg.seed != dataset.seed or dataset.smoke_max_points is not None:
        raise ValueError("Benchmark evaluation requires matching seeds and all original points")
    actual_policy = evaluation_policy(cfg.seed, dataset.max_points, dataset.block_size)
    if context["evaluation_policy"] != actual_policy:
        raise ValueError("Evaluation policy differs from the resolved dataset settings")
    split_digest = hashlib.sha256(raw).hexdigest()
    if context["training_split_sha256"] != split_digest:
        raise ValueError("Evaluation split differs from the checkpoint training split")
    if sha256(cfg.weight) != context["checkpoint_sha256"]:
        raise ValueError("Evaluation checkpoint SHA256 differs from its verified context")
    return dict(schema_version=1, protocol=protocol, split_sha256=split_digest,
                class_names=list(CLASS_NAMES), evaluation_context=context, evaluation_split=dataset.split,
                source_rooms={room: manifest["source_rooms"][room] for room in dataset.room_ids})


def summarize_predictions(cfg, dataset):
    root = Path(cfg.save_path)
    names = list(cfg.data.names)
    classes = int(cfg.data.num_classes)
    evidence = _area_holdout_evidence(cfg, dataset, names, classes)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    rooms = []
    for i, room in enumerate(dataset.room_ids):
        source = Path(dataset.room_cache_root) / "rooms" / room
        if not (source / "labels.npy").is_file():
            source = Path(dataset.room_cache_root) / room
        labels = np.load(source / "labels.npy", mmap_mode="r", allow_pickle=False)
        if evidence is not None:
            expected = evidence["source_rooms"][room]
            if (sha256(source / "metadata.json") != expected["metadata_sha256"]
                    or len(labels) != expected["num_points"]
                    or sha256(source / "labels.npy") != expected["cache_sha256"]["labels.npy"]):
                raise ValueError(f"Evaluation source identity or expected point count differs: {room}")
            if labels.ndim != 1 or labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels >= classes)):
                raise ValueError(f"Area-holdout metrics require every original S3DIS label: {room}")
        prediction = np.load(root / "result" / (dataset.get_data_name(i) + "_pred.npy"), allow_pickle=False)
        # Independently prove the fragment list covers every original point once.
        sample = dataset[i]
        if not np.array_equal(sample["segment"], labels):
            raise ValueError("Evaluation labels differ from the original room rows")
        ids = np.concatenate([np.asarray(f["index"]) for f in sample["fragment_list"]])
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(labels)):
            raise ValueError("Evaluation fragments have invalid point indices")
        counts = np.bincount(ids, minlength=len(labels))
        if not np.all(counts == 1):
            raise ValueError("Evaluation must cover every original point exactly once")
        del sample, ids, counts
        # Full-room reporting is intentionally required here.
        if prediction.shape != labels.shape:
            raise ValueError("Metrics require full-room prediction coverage; use a separate smoke report for subsets")
        if np.any((prediction < 0) | (prediction >= classes)):
            raise ValueError("Prediction contains an invalid class")
        valid = (labels >= 0) & (labels < classes)
        matrix = np.bincount(classes * labels[valid].astype(np.int64) + prediction[valid],
                             minlength=classes * classes).reshape(classes, classes)
        confusion += matrix
        rooms.append(dict(room_id=room, points=len(labels), evaluated_points=int(valid.sum()), coverage=1.0))
    if not confusion.sum():
        raise ValueError("No valid evaluation labels")
    tp = confusion.diagonal()
    target = confusion.sum(1)
    union = target + confusion.sum(0) - tp
    iou = np.divide(tp, union, out=np.zeros(classes, dtype=float), where=union > 0)
    accuracy = np.divide(tp, target, out=np.zeros(classes, dtype=float), where=target > 0)
    result = dict(status="PASS", scope="full rooms", metric_scale="fraction 0..1",
                  miou_13=float(iou.mean()), miou_present=float(iou[union > 0].mean()),
                  macc_13=float(accuracy.mean()), overall_accuracy=float(tp.sum() / confusion.sum()),
                  absent_union_classes=[names[i] for i in range(classes) if union[i] == 0],
                  per_class_iou=dict(zip(names, iou.tolist())), confusion_matrix=confusion.tolist(),
                  rooms=rooms, evaluated_points=int(confusion.sum()),
                  checkpoint=str(cfg.weight), absent_class_policy="zero in miou_13; excluded in miou_present")
    if evidence is not None:
        result.update(evidence)
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
