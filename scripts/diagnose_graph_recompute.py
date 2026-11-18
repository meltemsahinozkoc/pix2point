#!/usr/bin/env python3
"""Fixed-block oracle diagnostic: after replacing G2, should G3 be recomputed?

The clean counterpart supplies graph indices, never teacher targets. These are
paired diagnostics on selected full blocks, not full-room benchmark scores.
Pilot and DITR checkpoints retain their own preprocessing and split identities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from baseline.common import read_config, sha256, write_json
from baseline.data import CachedRooms, evaluation_blocks, manifest_path, rgb_noise_for_room
from baseline.runner import metric_summary
from models.dgcnn import DGCNNSeg, knn, to_model_input
from models.graph_variants import DGCNNSegWithGraphPolicy, nonself_neighbor_jaccard

CONDITIONS = ("clean", "noisy", "clean_replay", "partial_fixed", "partial_recomputed")


def file_identity(path):
    path = Path(path).expanduser().resolve()
    return {"path": str(path), "sha256": sha256(path)}


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def metrics(confusion):
    result = metric_summary(confusion)
    result["miou_present"] = result.pop("mIoU")
    result["miou13"] = sum(row["iou"] or 0. for row in result["per_class"]) / 13
    result["miou13_class_count"] = 13
    result["absent_classes"] = [i for i, row in enumerate(result["per_class"]) if row["union"] == 0]
    result["miou13_absent_class_policy"] = "union=0 contributes zero; denominator always 13"
    return result


def stored_room_identity(directory, room_id, *, verify_arrays):
    """Validate cached arrays only; never reparse or regenerate annotations."""
    meta = json.loads((directory / "metadata.json").read_text())
    names = {name + ".npy" for name in ("xyz", "rgb", "labels", "instance")}
    if meta.get("source", {}).get("room_id") != room_id or set(meta.get("cache_sha256", {})) != names:
        raise ValueError(f"Invalid cached room identity: {room_id}")
    n = meta.get("num_points")
    if type(n) is not int or n < 1:
        raise ValueError(f"Invalid cached room point count: {room_id}")
    if verify_arrays:
        for name, expected in meta["cache_sha256"].items():
            if sha256(directory / name) != expected:
                raise ValueError(f"Cached array SHA256 mismatch: {room_id}/{name}")
            array = np.load(directory / name, mmap_mode="r", allow_pickle=False)
            shape = (n, 3) if name in ("xyz.npy", "rgb.npy") else (n,)
            if array.shape != shape:
                raise ValueError(f"Cached array shape mismatch: {room_id}/{name}")
    return {"metadata": file_identity(directory / "metadata.json"), "num_points": n,
            "arrays_sha256": meta["cache_sha256"]}


def pilot_inputs(args, saved):
    config = read_config(args.config)
    split_path = manifest_path(config)
    split = json.loads(split_path.read_text())
    ignored = {"output_dir", "device", "rgb_noise_std", "noise_seed", "clean_graph_replay"}
    if saved.get("manifest_sha256") != sha256(split_path):
        raise ValueError("Checkpoint manifest mismatch")
    if set(saved["config"]) != set(config) or any(
            config[key] != saved["config"][key] for key in config if key not in ignored):
        raise ValueError("Checkpoint/config mismatch")
    if saved.get("kind") != config["kind"] or any(
            split[key] != config[key] for key in ("data_root", "kind", "split_seed", "val_fraction")):
        raise ValueError("Checkpoint/config/manifest identity mismatch")
    groups = [split[key] for key in ("train_pool", "val", "test")]
    if len(set(sum(groups, []))) != sum(map(len, groups)):
        raise ValueError("Pilot split contains overlapping or duplicate rooms")
    if config["graph_mode"] != "dynamic":
        raise ValueError("This diagnostic requires a dynamic-graph checkpoint")
    selection = json.loads(Path(args.selection).read_text())
    rooms = [item["room_id"] for item in selection]
    if not rooms or len(set(rooms)) != len(rooms) or not set(rooms) <= set(split["val"]):
        raise ValueError("Pilot selection must contain unique validation rooms")
    model_args = {key: config[key] for key in ("k", "emb_dims", "dropout")}
    sources = {}

    def blocks():
        cache = CachedRooms(Path(config["cache_root"]))
        for item in selection:
            room_id = item["room_id"]
            directory = Path(config["cache_root"]) / "rooms" / room_id
            sources[room_id] = stored_room_identity(directory, room_id, verify_arrays=True)
            room = cache.get(room_id)
            requested = {row["evaluation_block_ordinal"]: row["raw_point_indices"] for row in item["blocks"]}
            if (len(requested) != len(item["blocks"]) or len(requested) != item["selected_blocks"]
                    or not requested or any(type(i) is not int or i < 0 for i in requested)):
                raise ValueError(f"Invalid pilot block selection: {room_id}")
            seen = set()
            for ordinal, (features, labels, ids, valid) in enumerate(
                    evaluation_blocks(room, config["num_points"], config["block_size"])):
                if ordinal in requested:
                    if not valid.all() or not np.array_equal(ids, requested[ordinal]):
                        raise ValueError(f"Pilot raw IDs or full-block identity changed: {room_id}/{ordinal}")
                    seen.add(ordinal)
                    yield room_id, ordinal, features, labels, ids, len(room)
                if ordinal >= max(requested):
                    break
            if seen != set(requested):
                raise ValueError(f"Selected pilot blocks unavailable: {room_id}")

    provenance = {"config": file_identity(args.config), "split": file_identity(split_path),
                  "selection": file_identity(args.selection), "sources": sources,
                  "preprocessing": {"num_points": config["num_points"], "block_size": config["block_size"],
                                    "generator": "baseline.data.evaluation_blocks"}}
    return model_args, saved["model"], blocks(), provenance


def ditr_inputs(args, saved):
    # Keep the official runtime optional for old pilot diagnostics.
    from ditr_dgcnn.data import S3DISRoomFragments

    config = runpy.run_path(str(args.training_config))
    settings = json.loads(Path(args.settings).read_text())
    split = json.loads(Path(args.split).read_text())
    test = config["data"]["test"]
    root, split_path = Path(args.source_root).resolve(), Path(args.split).resolve()
    if (settings.get("stage") != "finetune" or settings["split_sha256"] != sha256(split_path)
            or Path(settings["source_root"]).resolve() != root
            or Path(settings["split_path"]).resolve() != split_path
            or Path(test["room_cache_root"]).resolve() != root
            or Path(test["split_path"]).resolve() != split_path):
        raise ValueError("DITR config/settings/source/split identity mismatch")
    if (test["type"] != "S3DISRoomFragments" or set(test["rooms"]) != set(split["test"])
            or test["max_points"] != settings["settings"]["EVAL_MAX_POINTS"]
            or test.get("seed", 0) != settings["settings"]["SEED"]
            or test.get("smoke_max_points") is not None or test.get("transform") not in (None, [])):
        raise ValueError("DITR evaluation preprocessing differs from saved settings")
    rooms = args.rooms
    if not rooms or len(set(rooms)) != len(rooms) or not set(rooms) <= set(split["test"]):
        raise ValueError("Requested DITR rooms must be unique members of the test split")
    model = config["model"]
    if model["type"] != "CachedDGCNNSegmentor" or model["in_channels"] != 6 or model["num_classes"] != 13:
        raise ValueError("Expected the six-channel, 13-class DGCNN segmentor")
    model_args = {key: model[key] for key in ("in_channels", "num_classes", "k", "emb_dims", "dropout")}
    state = saved["state_dict"]
    if not state or not all(key.startswith("student.") for key in state):
        raise ValueError("DITR checkpoint must contain only student.* state_dict keys")
    state = {key.removeprefix("student."): value for key, value in state.items()}
    # Preserve the complete declared list: the dataset enforces sealed protocols.
    dataset = S3DISRoomFragments(room_cache_root=root, rooms=split["test"], split_path=split_path,
                                max_points=test["max_points"], block_size=test.get("block_size", 1.5),
                                seed=test.get("seed", 0), split="test")
    sources = {}

    def blocks():
        for room_id in rooms:
            pack = dataset[dataset.room_ids.index(room_id)]
            directory = root / "rooms" / room_id
            if not (directory / "metadata.json").is_file():
                directory = root / room_id
            # S3DISRoomFragments has already checked all array and sealed hashes.
            sources[room_id] = stored_room_identity(directory, room_id, verify_arrays=False)
            full = [(i, fragment) for i, fragment in enumerate(pack["fragment_list"])
                    if len(fragment["point_ids"]) == test["max_points"]]
            if len(full) < args.blocks_per_room:
                raise ValueError(f"Too few full DITR fragments: {room_id}: {len(full)}")
            for ordinal, fragment in full[:args.blocks_per_room]:
                ids = fragment["point_ids"].numpy()
                yield (room_id, ordinal, fragment["feat"].numpy(),
                       pack["segment"][fragment["index"].numpy()], ids, pack["original_num_points"])

    provenance = {"training_config": file_identity(args.training_config), "settings": file_identity(args.settings),
                  "split": file_identity(split_path), "sources": sources, "requested_rooms": rooms,
                  "preprocessing": {"num_points": test["max_points"], "block_size": test.get("block_size", 1.5),
                                    "seed": test.get("seed", 0), "blocks_per_room": args.blocks_per_room,
                                    "generator": "ditr_dgcnn.data.S3DISRoomFragments", "split": "test"}}
    return model_args, state, blocks(), provenance


def corrupt_rgb(features, noise, args):
    result = np.array(features, dtype=np.float32, copy=True)
    if not np.isfinite(result).all() or np.any(result[:, 3:] < 0) or np.any(result[:, 3:] > 1):
        raise ValueError("Expected finite XYZ and RGB in [0,1]")
    rgb = result[:, 3:]
    rgb[:] = np.clip(rgb + args.sigma * noise if args.corruption == "gaussian"
                     else rgb * args.brightness, 0., 1.)
    if not np.array_equal(result[:, :3], features[:, :3]):
        raise ValueError("Corruption changed XYZ")
    return result


@torch.inference_mode()
def diagnose_block(model, original, clean, noisy, labels, *, atol, rtol):
    logits, graphs, checks = {}, {}, {}

    def close(name, actual, expected):
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise ValueError(f"Nonfinite logits: {name}")
        checks[name] = float((actual - expected).abs().max())
        if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
            raise ValueError(f"Logit invariant failed: {name}: {checks[name]}")

    def same_graph(name, actual, expected):
        if not torch.equal(actual, expected):
            raise ValueError(f"Graph invariant failed: {name}")
        checks[name] = 0

    for name, x in (("clean", clean), ("noisy", noisy)):
        logits[name], graphs[name] = model.forward_with_graphs(x)
        close(name + "_original_parity", logits[name], original(x))
    same_graph("RGB preserves G1", graphs["clean"]["layer1"], graphs["noisy"]["layer1"])
    replay, _ = model.forward_with_graphs(noisy, graphs=graphs["noisy"])
    close("noisy_full_replay", replay, logits["noisy"])
    logits["clean_replay"], graphs["clean_replay"] = model.forward_with_graphs(noisy, graphs=graphs["clean"])
    logits["partial_fixed"], graphs["partial_fixed"] = model.forward_with_graphs(
        noisy, graph_overrides={"layer2": graphs["clean"]["layer2"], "layer3": graphs["noisy"]["layer3"]})
    intermediate = []
    hook = model.encoder.ec2.register_forward_hook(lambda module, inputs, output: intermediate.append(output.max(-1)[0]))
    try:
        logits["partial_recomputed"], graphs["partial_recomputed"] = model.forward_with_graphs(
            noisy, graph_overrides={"layer2": graphs["clean"]["layer2"]})
    finally:
        hook.remove()
    same_graph("recomputed G3", graphs["partial_recomputed"]["layer3"], knn(intermediate[0], model.encoder.k))
    same_graph("fixed G3", graphs["partial_fixed"]["layer3"], graphs["noisy"]["layer3"])
    for condition in ("clean_replay", "partial_fixed", "partial_recomputed"):
        same_graph(condition + " G1", graphs[condition]["layer1"], graphs["clean"]["layer1"])
        same_graph(condition + " G2", graphs[condition]["layer2"], graphs["clean"]["layer2"])
    for layer in graphs["clean"]:
        same_graph("clean full replay " + layer, graphs["clean_replay"][layer], graphs["clean"][layer])
    if torch.equal(clean, noisy):
        for name in CONDITIONS:
            close("same_input_" + name, logits[name], logits["clean"])
    predictions = {}
    for name, value in logits.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite logits: {name}")
        predictions[name] = value.argmax(1)[0].cpu().numpy()
    confusions = {name: np.bincount(13 * labels + pred, minlength=169).reshape(13, 13)
                  for name, pred in predictions.items()}
    overlaps = {}
    for left, right in (("clean", "noisy"), ("partial_fixed", "partial_recomputed")):
        for layer in ("layer1", "layer2", "layer3"):
            overlap = nonself_neighbor_jaccard(graphs[left][layer], graphs[right][layer])
            if not torch.isfinite(overlap).all():
                raise ValueError("Nonfinite neighbor overlap; use k >= 2 and unique points")
            overlaps[f"{left}_vs_{right}_{layer}"] = float(overlap.mean())
    changed = (graphs["partial_fixed"]["layer3"].sort(-1)[0] !=
               graphs["partial_recomputed"]["layer3"].sort(-1)[0]).any(-1)[0].cpu().numpy()
    before, after = predictions["partial_fixed"] == labels, predictions["partial_recomputed"] == labels
    transitions = {"g3_changed_points": int(changed.sum()), "points": len(labels)}
    for name, mask in (("all", np.ones(len(labels), bool)), ("g3_changed", changed), ("g3_unchanged", ~changed)):
        transitions[name] = {"correct_to_wrong": int((mask & before & ~after).sum()),
                             "wrong_to_correct": int((mask & ~before & after).sum()),
                             "correct_to_correct": int((mask & before & after).sum()),
                             "wrong_to_wrong": int((mask & ~before & ~after).sum())}
    return confusions, overlaps, checks, transitions


def run(args):
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    checkpoint_identity = file_identity(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args, state, blocks, provenance = (pilot_inputs if args.format == "pilot" else ditr_inputs)(args, saved)
    if model_args["k"] < 2:
        raise ValueError("Neighbor overlap requires k >= 2")
    model = DGCNNSegWithGraphPolicy(**model_args).to(args.device).eval()
    original = DGCNNSeg(**model_args).to(args.device).eval()
    for instance in (model, original):
        instance.load_state_dict(state, strict=True)
    output.mkdir(parents=True, exist_ok=False)
    aggregate = {name: np.zeros((13, 13), np.int64) for name in CONDITIONS}
    rows, seen, noise, last_room = [], {}, None, None
    for room_id, ordinal, features, labels, ids, num_points in blocks:
        ids, labels = np.asarray(ids, dtype=np.int64), np.asarray(labels, dtype=np.int64)
        if (ids.ndim != 1 or len(ids) != len(features) or len(set(ids.tolist())) != len(ids)
                or np.any(ids < 0) or np.any(ids >= num_points) or labels.shape != ids.shape
                or np.any(labels < 0) or np.any(labels >= 13) or len(ids) < model_args["k"]):
            raise ValueError(f"Invalid full-block point IDs or labels: {room_id}/{ordinal}")
        visited = seen.setdefault(room_id, set())
        if visited.intersection(ids.tolist()):
            raise ValueError(f"Point counted twice in selected blocks: {room_id}")
        visited.update(ids.tolist())
        if room_id != last_room:
            noise = rgb_noise_for_room(room_id, num_points, args.noise_seed) if args.corruption == "gaussian" else None
            last_room = room_id
        noisy = corrupt_rgb(features, noise[ids] if noise is not None else None, args)
        clean_x, noisy_x = (to_model_input(x).to(args.device) for x in (features, noisy))
        confusion, overlap, checks, transitions = diagnose_block(
            model, original, clean_x, noisy_x, labels, atol=args.atol, rtol=args.rtol)
        for name in CONDITIONS:
            aggregate[name] += confusion[name]
        rows.append({"room_id": room_id, "block_ordinal": ordinal, "raw_point_indices": ids.tolist(),
                     "input_sha256": array_digest(features), "corrupted_input_sha256": array_digest(noisy),
                     "labels_sha256": array_digest(labels), "raw_point_ids_sha256": array_digest(ids),
                     "metrics": {name: metrics(value) for name, value in confusion.items()},
                     "neighbor_overlap": overlap, "invariant_max_abs_error": checks,
                     "correctness_transitions": transitions})
        print(f"{room_id} block {ordinal}: {len(ids)} points; invariants PASS", flush=True)
    if not rows:
        raise ValueError("No full blocks selected")
    summary = {name: metrics(value) for name, value in aggregate.items()}
    count = sum(len(row["raw_point_indices"]) for row in rows)
    overlaps = {key: sum(row["neighbor_overlap"][key] * len(row["raw_point_indices"]) for row in rows) / count
                for key in rows[0]["neighbor_overlap"]}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True)
    sources = [Path(__file__), REPO / "src/models/graph_variants.py", REPO / "src/models/dgcnn.py",
               REPO / "src/baseline/data.py", REPO / "src/baseline/runner.py"]
    if args.format == "ditr":
        sources += [REPO / "src/ditr_dgcnn/data.py", REPO / "src/ditr_dgcnn/splits.py"]
    if file_identity(args.checkpoint) != checkpoint_identity:
        raise ValueError("Checkpoint changed during evaluation")
    result = {"status": "PASS", "format": args.format, "scope": "Selected full-block oracle diagnostic; not full-room performance",
              "checkpoint": checkpoint_identity, "checkpoint_epoch": saved.get("epoch"),
              "model": model_args, "provenance": provenance, "git_commit": git.stdout.strip(),
              "source_files": [file_identity(path) for path in sources],
              "runtime": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "device": args.device},
              "corruption": {"type": args.corruption, "sigma": args.sigma if args.corruption == "gaussian" else None,
                             "brightness": args.brightness if args.corruption == "brightness" else None,
                             "noise_seed": args.noise_seed, "clip_rgb": [0, 1]},
              "logit_tolerance": {"atol": args.atol, "rtol": args.rtol},
              "rooms": len(seen), "blocks": rows, "counted_points": count,
              "metrics": summary, "neighbor_overlap": overlaps,
              "primary": {"metric": "point_accuracy", "contrast": "partial_recomputed minus partial_fixed",
                          "delta": summary["partial_recomputed"]["point_accuracy"] - summary["partial_fixed"]["point_accuracy"]}}
    write_json(output / "results.json", result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("pilot", "ditr"), required=True)
    for name in ("checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("config", "selection", "training-config", "settings", "source-root", "split"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--rooms", nargs="+")
    parser.add_argument("--blocks-per-room", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--corruption", choices=("gaussian", "brightness"), default="gaussian")
    parser.add_argument("--sigma", type=float, default=.1)
    parser.add_argument("--brightness", type=float, default=.6)
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args(argv)
    fields = ("config", "selection") if args.format == "pilot" else ("training_config", "settings", "source_root", "split", "rooms")
    if any(getattr(args, key) is None for key in fields):
        parser.error(f"{args.format} requires: {', '.join('--' + key.replace('_', '-') for key in fields)}")
    other = ("training_config", "settings", "source_root", "split", "rooms") if args.format == "pilot" else ("config", "selection")
    if any(getattr(args, key) is not None for key in other):
        parser.error("Pilot and DITR inputs cannot be mixed")
    if (args.blocks_per_room < 1 or args.noise_seed < 0
            or any(not np.isfinite(v) or v < 0 for v in (args.sigma, args.brightness, args.atol, args.rtol))):
        parser.error("Counts must be positive; seeds, transform values and tolerances finite and nonnegative")
    return args


if __name__ == "__main__":
    run(parse_args())
