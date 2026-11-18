"""Evaluate clean RGB, appearance shifts and graph replay on fixed S3DIS validation rooms."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from conditions import GRAPH_CONDITIONS, apply_condition, conditions, policy_digest
from replay import check_logits, graph_diagnostics, prediction, replay, transitions
from ditr_dgcnn._vendor.models import DGCNNSeg
from ditr_dgcnn.cache import sha256
from ditr_dgcnn.runtime import bootstrap
from ditr_dgcnn.splits import load_split
from models.graph_variants import DGCNNSegWithGraphPolicy

SPLIT = Path(__file__).with_name("split.json").resolve()


def load_models(checkpoint, mode, device):
    # Pointcept's trusted training checkpoints include numpy scalar optimizer metrics.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = saved["state_dict"]
    if not weights or not all(key.startswith("student.") for key in weights):
        raise ValueError("Expected a supervised Pointcept checkpoint containing student.* weights")
    state = {key.removeprefix("student."): tensor for key, tensor in weights.items()}
    if any(not torch.isfinite(tensor).all() for tensor in state.values()):
        raise ValueError("Checkpoint contains nonfinite student weights")
    architecture = dict(in_channels=6, num_classes=13, k=20, emb_dims=1024, dropout=.5)
    model = DGCNNSeg(**architecture)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    policy = None
    if mode == "graph":
        policy = DGCNNSegWithGraphPolicy(**architecture)
        policy.load_state_dict(state, strict=True)
        policy.to(device).eval()
    return model, policy, saved["epoch"]


def select_fragments(pack, room, max_points, smoke):
    """Keep raw point IDs while selecting the archived full-room or two-fragment evaluation."""
    fragments = pack["fragment_list"]
    ordinals = range(len(fragments))
    if smoke:
        lengths = [len(fragment["point_ids"]) for fragment in fragments]
        if max_points not in lengths:
            raise ValueError("The historical smoke test needs at least one full fragment")
        ordinals = sorted({lengths.index(max_points), int(np.argmin(lengths))})
    seen = np.zeros(len(room), dtype=bool)
    selected = []
    for ordinal in ordinals:
        fragment = fragments[ordinal]
        ids = fragment["point_ids"].numpy()
        index = fragment["index"].numpy()
        if (not len(ids) or (ids < 0).any() or (ids >= len(room)).any() or
                (index < 0).any() or (index >= len(pack["segment"])).any() or
                len(np.unique(ids)) != len(ids) or seen[ids].any() or
                not np.array_equal(ids, pack["original_point_ids"][index])):
            raise ValueError("Fragment repeated or changed a raw point ID")
        features = fragment["feat"].numpy()
        labels = pack["segment"][index]
        if (not np.array_equal(labels, room.labels[ids]) or
                not np.array_equal(features[:, 3:], (room.rgb[ids] / 255.).astype(np.float32))):
            raise ValueError("Fragment labels or original RGB differ from their raw point rows")
        seen[ids] = True
        selected.append((ordinal, features, labels, ids))
    if not smoke and not seen.all():
        raise ValueError("Full-room evaluation missed original points")
    return selected, seen


def input_tensor(features, k, device):
    from ditr_dgcnn.model import _batch_input
    data = dict(feat=torch.as_tensor(features, dtype=torch.float32, device=device),
                offset=torch.tensor([len(features)], dtype=torch.int64))
    return _batch_input(data, k, training=False)[0]


def with_rgb(original, rgb, ids):
    features = original.copy()
    features[:, 3:] = rgb[ids]
    return features


def normal_room(model, room_id, room, selected, device):
    predictions, parameters = {}, {}
    for condition in conditions():
        name = condition["id"]
        rgb, parameters[name] = apply_condition(room_id, room.xyz, room.rgb, condition)
        predicted = np.full(len(room), 255, np.uint8)
        for _, original, _, ids in selected:
            x = input_tensor(with_rgb(original, rgb, ids), model.encoder.k, device)
            predicted[ids] = prediction(model(x), len(ids))
        predictions[name] = predicted
    return predictions, parameters


def graph_room(model, policy, room_id, room, selected, device, folder):
    shifted, parameters = {}, {}
    for condition in conditions():
        name = condition["id"]
        if name in GRAPH_CONDITIONS:
            shifted[name], parameters[name] = apply_condition(room_id, room.xyz, room.rgb, condition)
    keys = ["clean__CC"] + [f"{name}__{pair}" for name in shifted for pair in ("NN", "NC", "CN")]
    predictions = {key: np.full(len(room), 255, np.uint8) for key in keys}
    checked_identity = False
    with (folder / "fragments.jsonl").open("x") as stream:
        for ordinal, original, labels, ids in selected:
            clean = input_tensor(original, model.encoder.k, device)
            clean_logits, clean_graphs = clean_state = policy.forward_with_graphs(clean)
            check_logits(clean_logits, model(clean))
            n = len(ids)
            predictions["clean__CC"][ids] = prediction(clean_logits, n)
            padded = n < clean.shape[-1]
            if not padded and not checked_identity:
                replay(model, policy, clean, clean, clean_state, n)
                checked_identity = True
            details = {}
            for name, rgb in shifted.items():
                noisy = input_tensor(with_rgb(original, rgb, ids), model.encoder.k, device)
                values, noisy_graphs = replay(model, policy, clean, noisy, clean_state, n)
                for pair in ("NN", "NC", "CN"):
                    predictions[f"{name}__{pair}"][ids] = values[pair]
                details[name] = dict(transitions_by_class=transitions(labels, values))
                if not padded:
                    details[name].update(graph_diagnostics(clean_graphs, noisy_graphs, labels))
            record = dict(fragment_ordinal=ordinal, num_points=n, padded=padded,
                          raw_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), conditions=details)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    if not checked_identity:
        raise ValueError("Graph evaluation needs an unpadded fragment for its clean-input control")
    return predictions, parameters


def confusion(labels, predicted, seen):
    if (predicted.shape != seen.shape or predicted.dtype != np.uint8
            or np.any(predicted[~seen] != 255) or np.any(predicted[seen] >= 13)):
        raise ValueError("Prediction coverage differs from the selected raw point IDs")
    pairs = labels[seen].astype(np.int64) * 13 + predicted[seen]
    return np.bincount(pairs, minlength=169).reshape(13, 13)


def score(matrix):
    diagonal = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - diagonal
    iou = np.divide(diagonal, union, out=np.zeros(13), where=union > 0)
    return dict(miou13=float(iou.mean()), point_accuracy=float(diagonal.sum() / matrix.sum()),
                per_class_iou=iou.tolist(), confusion=matrix.tolist())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def evaluate(args):
    bootstrap(args.ditr_root)
    from baseline.data import rgb_noise_for_room
    from ditr_dgcnn.data import S3DISRoomFragments
    from ditr_dgcnn.model import _batch_input
    from models.dgcnn import knn

    split = load_split(args.split, require_class_names=True)
    if args.split.resolve() != SPLIT and split != load_split(SPLIT, require_class_names=True):
        raise ValueError("--split must contain the same room lists as the November split.json")
    rooms = args.room or (split["val"][:1] if args.smoke else split["val"])
    dataset = S3DISRoomFragments(room_cache_root=args.rooms, rooms=rooms, split_path=args.split, split="val",
                                 max_points=4096, block_size=1.5, seed=0)
    model, policy, epoch = load_models(args.checkpoint, args.mode, args.device)
    if not args.smoke and epoch != 70:
        raise ValueError("Full evaluation requires the completed epoch-70 checkpoint; use --smoke for a trial")
    sources = [evaluate, apply_condition, replay, rgb_noise_for_room, S3DISRoomFragments,
               _batch_input, DGCNNSeg, DGCNNSegWithGraphPolicy, knn]
    settings = dict(mode=args.mode, smoke=args.smoke, device=args.device, rooms=rooms, epoch=epoch,
                    sources={fn.__module__: sha256(Path(inspect.getfile(fn))) for fn in sources},
                    checkpoint_sha256=sha256(args.checkpoint), split_sha256=sha256(args.split),
                    policy_sha256=policy_digest(), source_rooms=str(args.rooms.resolve()),
                    torch_version=str(torch.__version__), numpy_version=np.__version__)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    manifest = out / "run.json"
    if args.resume:
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("Resume requires the same rooms, checkpoint, software and evaluation settings")
    else:
        if any(out.iterdir()):
            raise FileExistsError(f"Choose an empty output directory or use --resume: {out}")
        with manifest.open("x") as stream:
            json.dump(settings, stream, indent=2)
    room_root = out / "rooms"
    room_root.mkdir(exist_ok=True)
    total, rows = {}, []
    for index, room_id in enumerate(rooms):
        folder = room_root / room_id.replace("/", "__")
        pack = dataset[index]
        room = dataset._get_room(room_id)
        source_hash = sha256(dataset._room_path(room_id) / "metadata.json")
        selected, seen = select_fragments(pack, room, dataset.max_points, args.smoke)
        if args.resume and folder.is_dir():
            if sha256(folder / "result.json") != (folder / "complete.sha256").read_text().strip():
                raise ValueError(f"Completed room metadata changed for {room_id}")
            row = json.loads((folder / "result.json").read_text())
            if (row["room_id"] != room_id or row["source_sha256"] != source_hash or
                    row["counted_points"] != int(seen.sum()) or row["num_points"] != len(room) or
                    row["fragments"] != len(selected) or
                    row["predictions_sha256"] != sha256(folder / "predictions.npz")):
                raise ValueError(f"Completed inputs or predictions changed for {room_id}")
            if args.mode == "graph" and row["diagnostics_sha256"] != sha256(folder / "fragments.jsonl"):
                raise ValueError(f"Graph diagnostics changed for {room_id}")
            with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
                matrices = {key: confusion(room.labels, arrays[key], seen) for key in arrays.files}
        else:
            with TemporaryDirectory(dir=room_root) as stage:
                target = Path(stage) / "room"
                target.mkdir()
                if policy is None:
                    predictions, params = normal_room(model, room_id, room, selected, args.device)
                else:
                    predictions, params = graph_room(model, policy, room_id, room, selected, args.device, target)
                matrices = {key: confusion(room.labels, values, seen) for key, values in predictions.items()}
                np.savez_compressed(target / "predictions.npz", **predictions)
                row = dict(room_id=room_id, num_points=len(room), counted_points=int(seen.sum()),
                           fragments=len(selected), source_sha256=source_hash, parameters=params,
                           predictions_sha256=sha256(target / "predictions.npz"))
                if policy is not None:
                    row["diagnostics_sha256"] = sha256(target / "fragments.jsonl")
                write_json(target / "result.json", row)
                (target / "complete.sha256").write_text(sha256(target / "result.json") + "\n")
                target.rename(folder)
                del predictions
        for key, matrix in matrices.items():
            if key not in total:
                total[key] = np.zeros((13, 13), dtype=np.int64)
            total[key] += matrix
        rows.append(dict(room_id=room_id, points=row["counted_points"], fragments=row["fragments"]))
        print(f"{index + 1}/{len(rooms)} {room_id}: {row['counted_points']} points", flush=True)
        dataset._loaded.clear()
        del pack, room, selected, seen
    result = dict(**settings, observed_counts=dict(rooms=len(rows), points=sum(r["points"] for r in rows),
                  fragments=sum(r["fragments"] for r in rows)), class_names=dataset.class_names,
                  scores={key: score(matrix) for key, matrix in total.items()})
    # Publish a complete summary only after every requested room is accounted for.
    summary = out / "results.json"
    if summary.exists():
        if json.loads(summary.read_text()) != result:
            raise ValueError("Saved summary differs from metrics rebuilt from raw predictions")
    else:
        temporary = out / "results.json.tmp"
        write_json(temporary, result)
        temporary.replace(summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ditr-root", type=Path, required=True)
    parser.add_argument("--rooms", type=Path, required=True, help="Root containing the S3DIS room arrays")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted supervised model_last.pth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("normal", "graph"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--room", action="append", help="Evaluate one named validation room (repeatable)")
    parser.add_argument("--smoke", action="store_true", help="First full and shortest fragment, first room by default")
    parser.add_argument("--resume", action="store_true", help="Continue a matching run from completed rooms")
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args)


if __name__ == "__main__":
    main()
