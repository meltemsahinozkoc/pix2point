"""13-class segmentation fine-tuning from a distilled encoder (or from scratch with init_encoder=null).

The loop matches baseline.runner (Adam, flattened cross entropy, make_sample blocks, best checkpoint by
validation mIoU) and evaluation is baseline.runner.evaluate itself, so a scratch control run through this
module differs from a distilled run only in the encoder initialisation. Inference uses XYZRGB only.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from baseline.common import sha256, write_json
from baseline.data import CachedRooms, evaluation_blocks, manifest_path
from baseline.runner import evaluate
from data import s3dis
from distillation.config import manifest_kind, seed_everything, write_provenance
from distillation.model import load_encoder
from models.dgcnn import count_parameters, to_model_input
from models.graph_variants import DGCNNSegWithGraphPolicy

# Fields baseline.runner.evaluate reads beyond the fine-tuning config: clean, unreplayed evaluation.
_EVAL_DEFAULTS = {"rgb_noise_std": 0.0, "noise_seed": 0, "clean_graph_replay": False, "geometry_k": 64}


def eval_config(config: dict) -> dict:
    return {**config, **_EVAL_DEFAULTS}


def build_model(config: dict, device: torch.device) -> DGCNNSegWithGraphPolicy:
    return DGCNNSegWithGraphPolicy(k=config["k"], emb_dims=config["emb_dims"], dropout=config["dropout"],
                                   graph_mode=config["graph_mode"]).to(device)


def _check_cache(config: dict, rooms: list[str]) -> None:
    for room_id in rooms:
        directory = Path(config["cache_root"]) / "rooms" / room_id
        metadata = json.loads((directory / "metadata.json").read_text())
        for name, expected in metadata["cache_sha256"].items():
            if sha256(directory / name) != expected:
                raise ValueError(f"Corrupt cache: {room_id}/{name}")


@torch.no_grad()
def predict_room(model, room: s3dis.Room, config: dict, device: torch.device) -> np.ndarray:
    """Prediction for every raw point of a room, using the deterministic evaluation blocks."""
    model.eval()
    prediction = np.full(len(room), -1, np.int64)
    items = []

    def consume(items):
        x = to_model_input(np.stack([b[0] for b in items])).to(device)
        labels = model(x).argmax(1).cpu().numpy()
        for i, (_, _, indices, valid) in enumerate(items):
            prediction[indices[valid]] = labels[i, valid]

    for block in evaluation_blocks(room, config["num_points"], config["block_size"]):
        items.append(block)
        if len(items) == config["batch_size"]:
            consume(items)
            items = []
    if items:
        consume(items)
    if (prediction < 0).any():
        raise RuntimeError("uncovered points in prediction")
    return prediction


def _run(config_path: Path, config: dict, checkpoint: Path | None, split: str, allow_test: bool) -> Path:
    if split == "test" and (not allow_test or checkpoint is None):
        raise ValueError("Final Area_5 access requires an eval-only checkpoint, --split test and --allow-test")
    if checkpoint is None and split != "val":
        raise ValueError("Fine-tuning selects checkpoints on val only")
    out = Path(config["output_dir"]).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Run output exists; choose a fresh directory: {out}")
    manifest = json.loads(manifest_path(config).read_text())
    for key in ("data_root", "split_seed", "val_fraction"):
        if manifest[key] != config[key]:
            raise ValueError(f"Config/manifest mismatch: {key}")
    if manifest["kind"] != manifest_kind(config) or manifest["class_names"] != s3dis.CLASSES:
        raise ValueError("Config kind or class mapping does not match the prepared room cache")
    train_rooms = manifest["label_subsets"][str(float(config["label_fraction"]))]
    eval_rooms = manifest[split]
    _check_cache(config, eval_rooms if checkpoint else train_rooms + eval_rooms)
    seed_everything(config["seed"], config["device"])
    device = torch.device(config["device"])
    model = build_model(config, device)
    init = {"init_encoder": None, "note": "scratch control: encoder randomly initialised with this seed"}
    saved = None
    if checkpoint:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        for key in config:
            if key not in {"output_dir", "device"} and saved["config"][key] != config[key]:
                raise ValueError(f"Checkpoint/config mismatch: {key}")
        if saved["manifest_sha256"] != sha256(manifest_path(config)):
            raise ValueError("Checkpoint manifest mismatch")  # as in baseline.runner: same room lists only
        model.load_state_dict(saved["model"])
        init = saved["init"]
    elif config["init_encoder"]:
        init = load_encoder(model, Path(config["init_encoder"]), device, config)
    out.mkdir(parents=True, exist_ok=False)
    provenance = write_provenance(out, config_path, config, {"manifest_sha256": sha256(manifest_path(config)),
                                                             "init": init})
    write_json(out / "manifest.json", manifest)
    mode = "eval" if checkpoint else "finetune"
    write_json(out / "run.json", {"status": "running", "kind": config["kind"], "mode": mode, "split": split,
                                  "params": count_parameters(model), "init": init})
    cache = CachedRooms(Path(config["cache_root"]))
    econfig = eval_config(config)
    if checkpoint:
        result = evaluate(model, cache, eval_rooms, econfig, device)
        result.update({"split": split, "checkpoint": str(Path(checkpoint).resolve()),
                       "checkpoint_sha256": sha256(Path(checkpoint)), "checkpoint_epoch": saved["epoch"]})
        write_json(out / "evaluation.json", result)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
        best = -1.
        rng = np.random.default_rng(config["seed"])
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            loss_sum, started = 0., time.time()
            for _ in range(config["steps_per_epoch"]):
                samples = []
                for _ in range(config["batch_size"]):
                    room_id = train_rooms[int(rng.integers(len(train_rooms)))]
                    samples.append(s3dis.make_sample(cache.get(room_id), n=config["num_points"],
                                                     block=config["block_size"], voxel=config["voxel_size"],
                                                     seed=int(rng.integers(2 ** 32))))
                x = to_model_input(np.stack([s[0] for s in samples])).to(device)
                y = torch.from_numpy(np.stack([s[1] for s in samples])).to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                if logits.shape != (config["batch_size"], 13, config["num_points"]):
                    raise RuntimeError(f"unexpected logits shape {tuple(logits.shape)}")
                loss = F.cross_entropy(logits.transpose(1, 2).reshape(-1, 13), y.reshape(-1))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
            train_seconds = time.time() - started
            validation = evaluate(model, cache, eval_rooms, econfig, device)
            score = validation["mIoU"]
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "config": config,
                     "init": init, "manifest_sha256": provenance["manifest_sha256"], "kind": config["kind"]}
            torch.save(state, out / "last.pt")
            improved = score > best
            if improved:
                best = score
                torch.save(state, out / "best.pt")
                write_json(out / "validation.json", {**validation, "epoch": epoch, "split": "val"})
            row = {"epoch": epoch, "train_loss": loss_sum / config["steps_per_epoch"], "train_seconds": train_seconds,
                   "val_mIoU": score, "val_point_accuracy": validation["point_accuracy"],
                   "best_checkpoint_updated": improved, "val": validation, "kind": config["kind"]}
            with (out / "epochs.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "val"}), flush=True)
    write_json(out / "run.json", {"status": "complete", "kind": config["kind"], "mode": mode, "split": split,
                                  "params": count_parameters(model), "init": init})
    return out


def run(config_path: Path, config: dict, checkpoint: Path | None = None, split: str = "val",
        allow_test: bool = False) -> Path:
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, torch.get_num_threads())
    try:
        return _run(config_path, config, checkpoint, split, allow_test)
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cudnn.benchmark = previous[2]
        torch.backends.cudnn.deterministic = previous[3]
        torch.set_num_threads(previous[4])
