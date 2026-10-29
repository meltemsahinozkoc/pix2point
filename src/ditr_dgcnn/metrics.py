"""Recompute explicit confusion-matrix metrics from official tester predictions."""
import json
from pathlib import Path
import numpy as np


def summarize_predictions(cfg, dataset):
    root = Path(cfg.save_path)
    names = list(cfg.data.names)
    classes = int(cfg.data.num_classes)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    rooms = []
    for i, room in enumerate(dataset.room_ids):
        source = Path(dataset.room_cache_root) / "rooms" / room
        if not (source / "labels.npy").is_file():
            source = Path(dataset.room_cache_root) / room
        labels = np.load(source / "labels.npy", mmap_mode="r", allow_pickle=False)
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
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
