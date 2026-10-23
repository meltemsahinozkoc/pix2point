"""Scratch training and held-out room evaluation, with explicit run provenance."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import s3dis
from models.dgcnn import to_model_input, count_parameters
from models.graph_variants import DGCNNSegWithGraphPolicy
from baseline.common import sha256, write_json
from baseline.data import CachedRooms, evaluation_blocks, manifest_path

REPO = Path(__file__).resolve().parents[2]


def metric_summary(confusion: np.ndarray) -> dict:
    confusion = np.asarray(confusion, dtype=np.int64)
    true, predicted = confusion.sum(1), confusion.sum(0)
    intersection = np.diag(confusion)
    union = true + predicted - intersection
    present = union > 0
    per_class = [{"name": name, "target_points": int(true[i]), "predicted_points": int(predicted[i]),
                  "intersection": int(intersection[i]), "union": int(union[i]),
                  "iou": float(intersection[i] / union[i]) if present[i] else None}
                 for i, name in enumerate(s3dis.CLASSES)]
    return {"mIoU": float(np.mean(intersection[present] / union[present])) if present.any() else None,
            "point_accuracy": float(intersection.sum() / true.sum()) if true.sum() else None,
            "counted_points": int(true.sum()), "miou_class_count": int(present.sum()),
            "class_names": s3dis.CLASSES, "per_class": per_class,
            "absent_class_policy": "union=0 => IoU=null, excluded from macro mIoU; present predicted-only classes have IoU=0",
            "confusion": confusion.tolist(), "confusion_orientation": "rows=target, columns=prediction"}


@torch.no_grad()
def evaluate(model, cache: CachedRooms, room_ids: list[str], config: dict, device: torch.device) -> dict:
    model.eval()
    confusion = np.zeros((13, 13), np.int64)
    coverage, loss_sum, n_total = [], 0., 0
    started = time.time()
    for room_id in room_ids:
        room = cache.get(room_id)
        seen = np.zeros(len(room), np.uint8)
        blocks = []
        batches = 0

        def consume(items):
            nonlocal loss_sum, n_total, batches
            x = to_model_input(np.stack([b[0] for b in items])).to(device)
            y = torch.from_numpy(np.stack([b[1] for b in items])).to(device)
            mask = torch.from_numpy(np.stack([b[3] for b in items])).to(device)
            if config["clean_graph_replay"]:
                clean_features = np.stack([b[0] for b in items]).copy()
                for i, (_, _, indices, _) in enumerate(items):
                    clean_features[i, :, 3:] = room.rgb[indices] / 255.
                _, clean_graphs = model.forward_with_graphs(to_model_input(clean_features).to(device))
                logits, _ = model.forward_with_graphs(x, graphs=clean_graphs)
            else:
                logits = model(x)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite evaluation logits")
            losses = F.cross_entropy(logits, y, reduction="none")
            loss_sum += float(losses[mask].sum())
            n_total += int(mask.sum())
            predictions = logits.argmax(1).cpu().numpy()
            for i, (_, labels, indices, valid) in enumerate(items):
                raw_indices = indices[valid]
                if np.any(seen[raw_indices]):
                    raise RuntimeError(f"{room_id}: duplicate evaluation point")
                seen[raw_indices] = 1
                values = 13 * labels[valid] + predictions[i, valid]
                confusion[:] += np.bincount(values, minlength=169).reshape(13, 13)
            batches += 1

        for block in evaluation_blocks(room, config["num_points"], config["block_size"],
                                       config["rgb_noise_std"], config["noise_seed"]):
            blocks.append(block)
            if len(blocks) == config["batch_size"]:
                consume(blocks)
                blocks = []
        if blocks:
            consume(blocks)
        if not seen.all():
            raise RuntimeError(f"{room_id}: uncovered evaluation points")
        coverage.append({"room_id": room_id, "raw_points": len(room), "covered_points": int(seen.sum()),
                         "coverage": 1.0, "batches": batches})
        print(f"eval {room_id}: covered={len(room)} all raw points", flush=True)
    result = metric_summary(confusion)
    result.update({"loss": loss_sum / n_total if n_total else None,
                   "rooms": coverage, "evaluation_seconds": time.time() - started,
                   "coverage_policy": "Every annotation-concatenation raw point exactly once; repeated padding excluded",
                   "kind": config["kind"], "evaluation": "held-out-all-point-room",
                   "graph_mode": config["graph_mode"], "geometry_k": config["geometry_k"],
                   "rgb_noise_std": config["rgb_noise_std"], "noise_seed": config["noise_seed"],
                   "clean_graph_replay": config["clean_graph_replay"],
                   "graph_replay_note": ("ORACLE DIAGNOSTIC: graphs from uncorrupted inputs replayed on corrupted features with the same checkpoint; requires clean inputs and is not a deployable robustness method" if config["clean_graph_replay"] else "Graphs computed normally from the evaluated inputs"),
                   "noise_protocol": "One unit Gaussian per raw annotation point and RGB channel; SHA256(noise_seed|Area/room) seeds numpy RNG; same draw across chunks/models/sigmas; RGB [0,1] clipped after noise; XYZ/labels unchanged"})
    return result


def _git(*args) -> str:
    proc = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unavailable"


def _snapshot(out: Path, config_path: Path, config: dict, manifest: dict, rooms: list[str]) -> dict:
    shutil.copyfile(config_path, out / "source_config.json")
    write_json(out / "config.json", config)
    write_json(out / "manifest.json", manifest)
    source_hashes = {}
    paths = list((REPO / "src").rglob("*.py")) + [REPO / "scripts" / n for n in
             ("check_dataset.py", "prepare_baseline.py", "train_baseline.py")]
    paths.append(REPO / "requirements-baseline.txt")
    for source in sorted(paths):
        relative = source.relative_to(REPO)
        target = out / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_hashes[str(relative)] = sha256(source)
    room_metadata = {}
    for room_id in rooms:
        source = Path(config["cache_root"]) / "rooms" / room_id / "metadata.json"
        target = out / "cache_provenance" / room_id / "metadata.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        room_metadata[room_id] = sha256(source)
    provenance = {
        "kind": config["kind"], "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "git_head": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current"),
        "git_status": _git("status", "--porcelain"), "git_diff_sha256": __import__("hashlib").sha256(_git("diff", "HEAD").encode()).hexdigest(),
        "source_sha256": source_hashes, "room_metadata_sha256": room_metadata,
        "manifest_sha256": sha256(manifest_path(config)), "config_sha256": sha256(out / "config.json"),
        "seed": config["seed"], "split_seed": config["split_seed"],
        "determinism": "Fixed RNG seeds and deterministic torch algorithms; same hardware/software required for replay.",
        "command": sys.argv,
    }
    write_json(out / "provenance.json", provenance)
    return provenance


def _run(config_path: Path, config: dict, checkpoint: Path | None = None, split: str = "val", allow_test: bool = False) -> Path:
    if split == "test" and (not allow_test or checkpoint is None):
        raise ValueError("Final Area_5 access requires --eval-only CHECKPOINT --split test --allow-test")
    if checkpoint is None and split != "val":
        raise ValueError("Training selects checkpoints on val only")
    if checkpoint is None and config["clean_graph_replay"]:
        raise ValueError("clean_graph_replay is an eval-only oracle diagnostic")
    if checkpoint is None and config["rgb_noise_std"] != 0:
        raise ValueError("Scratch training must be clean: rgb_noise_std=0")
    out = Path(config["output_dir"]).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Run output exists; choose a fresh directory: {out}")
    manifest = json.loads(manifest_path(config).read_text())
    for key in ("data_root", "kind", "split_seed", "val_fraction"):
        if manifest[key] != config[key]:
            raise ValueError(f"Config/manifest mismatch: {key}")
    if manifest["class_names"] != s3dis.CLASSES:
        raise ValueError("Class mapping mismatch")
    train_rooms = manifest["label_subsets"][str(float(config["label_fraction"]))]
    eval_rooms = manifest[split]
    touched_rooms = eval_rooms if checkpoint else train_rooms + eval_rooms
    cache = CachedRooms(Path(config["cache_root"]))
    for room_id in touched_rooms:
        # Validate cached bytes once before optimization, never per batch.
        directory = Path(config["cache_root"]) / "rooms" / room_id
        metadata = json.loads((directory / "metadata.json").read_text())
        for name, expected in metadata["cache_sha256"].items():
            if sha256(directory / name) != expected:
                raise ValueError(f"Corrupt cache: {room_id}/{name}")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    # Prevent excessive CPU threads on small smoke fixtures. Full runs use CUDA.
    if config["device"] == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(config["device"])
    model = DGCNNSegWithGraphPolicy(k=config["k"], emb_dims=config["emb_dims"], dropout=config["dropout"],
                                  graph_mode=config["graph_mode"], geometry_k=config["geometry_k"]).to(device)
    saved = None
    if checkpoint:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        for key in config:
            if key not in {"output_dir", "device", "rgb_noise_std", "noise_seed", "clean_graph_replay"} and saved["config"][key] != config[key]:
                raise ValueError(f"Checkpoint/config mismatch: {key}")
        if saved["manifest_sha256"] != sha256(manifest_path(config)):
            raise ValueError("Checkpoint manifest mismatch")
        model.load_state_dict(saved["model"])
    out = Path(config["output_dir"]).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    provenance = _snapshot(out, config_path, config, manifest, touched_rooms)
    write_json(out / "run.json", {"status": "running", "kind": config["kind"], "mode": "eval" if checkpoint else "train",
                                "split": split, "params": count_parameters(model)})
    if checkpoint:
        result = evaluate(model, cache, eval_rooms, config, device)
        result.update({"split": split, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256(checkpoint),
                       "checkpoint_epoch": saved["epoch"]})
        write_json(out / "evaluation.json", result)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
        best = -1.
        train_rng = np.random.default_rng(seed)
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            loss_sum, started = 0., time.time()
            for step in range(config["steps_per_epoch"]):
                samples = []
                for _ in range(config["batch_size"]):
                    room_id = train_rooms[int(train_rng.integers(len(train_rooms)))]
                    sample_seed = int(train_rng.integers(2**32))
                    samples.append(s3dis.make_sample(cache.get(room_id), n=config["num_points"],
                                   block=config["block_size"], voxel=config["voxel_size"], seed=sample_seed))
                x = to_model_input(np.stack([s[0] for s in samples])).to(device)
                y = torch.from_numpy(np.stack([s[1] for s in samples])).to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                # 2-D logits use the deterministic CUDA NLL path in torch 2.4;
                # 3-D cross_entropy(reduction="mean") would refuse strict mode.
                loss = F.cross_entropy(logits.transpose(1, 2).reshape(-1, 13), y.reshape(-1))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
            train_seconds = time.time() - started
            validation = evaluate(model, cache, eval_rooms, config, device)
            score = validation["mIoU"]
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                     "config": config, "manifest_sha256": provenance["manifest_sha256"],
                     "config_sha256": provenance["config_sha256"], "kind": config["kind"]}
            torch.save(state, out / "last.pt")
            improved = score > best
            if improved:
                best = score
                torch.save(state, out / "best.pt")
                write_json(out / "validation.json", {**validation, "epoch": epoch, "split": "val"})
            row = {"epoch": epoch, "train_loss": loss_sum / config["steps_per_epoch"],
                   "train_seconds": train_seconds, "val_mIoU": score,
                   "val_point_accuracy": validation["point_accuracy"], "best_checkpoint_updated": improved,
                   "val": validation, "kind": config["kind"]}
            with (out / "epochs.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "val"}), flush=True)
    write_json(out / "run.json", {"status": "complete", "kind": config["kind"], "mode": "eval" if checkpoint else "train",
                                "split": split, "params": count_parameters(model)})
    return out


def run(config_path: Path, config: dict, checkpoint: Path | None = None, split: str = "val", allow_test: bool = False) -> Path:
    """Restore process-wide torch settings when embedded in tests or notebooks."""
    previous = (torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                torch.get_num_threads())
    try:
        return _run(config_path, config, checkpoint, split, allow_test)
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cudnn.benchmark = previous[2]
        torch.backends.cudnn.deterministic = previous[3]
        torch.set_num_threads(previous[4])
