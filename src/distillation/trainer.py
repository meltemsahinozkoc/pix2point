"""Masked-cosine feature distillation of DINOv2-S targets into the DGCNN encoder.

Blocks are sampled exactly as in scratch training (s3dis.make_sample); the raw point indices it returns
select both the student input and the cached teacher targets. Labels are never used. The DINOv2 teacher
is not loaded here: its features are fixed in the target cache.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from baseline.common import sha256, write_json
from baseline.data import CachedRooms, evaluation_blocks, manifest_path
from data import s3dis
from distillation.config import manifest_kind, seed_everything, write_provenance
from distillation.loss import masked_cosine_loss
from distillation.model import DistillStudent, save_encoder
from distillation.targets import TargetStore
from models.dgcnn import count_parameters, to_model_input


def select_rooms(manifest: dict, split: str | None, areas: list[str], store: TargetStore) -> tuple[list[str], list[str]]:
    """Manifest rooms of `split` in `areas` with cached targets, plus those lacking targets."""
    if split is None:
        return [], []
    rooms = [r for r in manifest[split] if r.split("/")[0] in areas]
    return [r for r in rooms if store.has(r)], [r for r in rooms if not store.has(r)]


def _batch_targets(store: TargetStore, room_ids: list[str], indices: list[np.ndarray]):
    targets, valid = [], []
    for room_id, idx in zip(room_ids, indices):
        room = store.get(room_id)
        targets.append(np.asarray(room["target"][idx], dtype=np.float32))
        valid.append(np.asarray(room["valid"][idx], dtype=bool))
    return torch.from_numpy(np.stack(targets)), torch.from_numpy(np.stack(valid))


def _grad_norm(module: torch.nn.Module) -> float:
    norms = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.


@torch.no_grad()
def monitor(student: DistillStudent, cache: CachedRooms, store: TargetStore, rooms: list[str], config: dict,
            device: torch.device) -> dict:
    """Held-out cosine on every raw point of the monitor rooms (deterministic blocks; padding masked)."""
    student.eval()
    loss_sum, cos_sum, valid_points, points = 0., 0., 0, 0
    for room_id in rooms:
        room, targets = cache.get(room_id), store.get(room_id)
        items = []

        def consume(items):
            nonlocal loss_sum, cos_sum, valid_points, points
            x = to_model_input(np.stack([b[0] for b in items])).to(device)
            idx = [b[2] for b in items]
            mask = torch.from_numpy(np.stack([b[3] for b in items]))
            t = torch.from_numpy(np.stack([np.asarray(targets["target"][i], np.float32) for i in idx]))
            v = torch.from_numpy(np.stack([np.asarray(targets["valid"][i], bool) for i in idx])) & mask
            points += int(mask.sum())
            if not v.any():
                return
            loss, cos = masked_cosine_loss(student(x), t.to(device), v.to(device))
            n = int(v.sum())
            loss_sum += float(loss) * n
            cos_sum += float(cos) * n
            valid_points += n

        for block in evaluation_blocks(room, config["num_points"], config["block_size"]):
            items.append(block)
            if len(items) == config["batch_size"]:
                consume(items)
                items = []
        if items:
            consume(items)
    return {"rooms": len(rooms), "points": points, "valid_points": valid_points,
            "valid_fraction": valid_points / points if points else None,
            "kd_loss": loss_sum / valid_points if valid_points else None,
            "cosine": cos_sum / valid_points if valid_points else None}


def run_distillation(config_path: Path, config: dict) -> Path:
    out = Path(config["output_dir"]).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Run output exists; choose a fresh directory: {out}")
    manifest = json.loads(manifest_path(config).read_text())
    for key in ("split_seed", "val_fraction"):
        if manifest[key] != config[key]:
            raise ValueError(f"Config/manifest mismatch: {key}")
    if manifest["kind"] != manifest_kind(config):
        raise ValueError("Config kind does not match the prepared room cache")
    cache = CachedRooms(Path(config["cache_root"]))
    store = TargetStore(Path(config["target_root"]), Path(config["cache_root"]))
    train_rooms, train_missing = select_rooms(manifest, config["train_split"], config["areas"], store)
    monitor_rooms, monitor_missing = select_rooms(manifest, config["monitor_split"], config["areas"], store)
    if not train_rooms:
        raise ValueError("No training rooms with teacher targets")
    target_meta = {r: store.metadata(r) for r in train_rooms + monitor_rooms}
    for room_id in train_rooms + monitor_rooms:
        store.get(room_id)  # verifies alignment with the room cache and target hashes once, before training
    teacher = {m["teacher"]["hub_model"] for m in target_meta.values()}
    if len(teacher) != 1:
        raise ValueError(f"Rooms were built with different teachers: {teacher}")
    seed_everything(config["seed"], config["device"])
    device = torch.device(config["device"])
    student = DistillStudent(k=config["k"], emb_dims=config["emb_dims"], teacher_dim=config["teacher_dim"],
                             graph_mode=config["graph_mode"]).to(device)
    out.mkdir(parents=True, exist_ok=False)
    coverage = {r: target_meta[r]["stats"] for r in train_rooms + monitor_rooms}
    total_points = sum(c["num_points"] for r, c in coverage.items() if r in train_rooms)
    valid_points = sum(c["valid_points"] for r, c in coverage.items() if r in train_rooms)
    rooms_record = {"train_rooms": train_rooms, "train_rooms_without_targets": train_missing,
                    "monitor_rooms": monitor_rooms, "monitor_rooms_without_targets": monitor_missing,
                    "train_target_coverage": valid_points / total_points, "per_room_target_stats": coverage,
                    "target_metadata_sha256": {r: sha256(Path(config["target_root"]) / "rooms" / r / "metadata.json")
                                               for r in target_meta}}
    write_json(out / "rooms.json", rooms_record)
    write_provenance(out, config_path, config, {"manifest_sha256": sha256(manifest_path(config)),
                                                 "teacher": next(iter(target_meta.values()))["teacher"]})
    write_json(out / "run.json", {"status": "running", "kind": config["kind"], "mode": "distill",
                                  "params": count_parameters(student), "train_rooms": len(train_rooms)})
    print(json.dumps({"train_rooms": len(train_rooms), "monitor_rooms": len(monitor_rooms),
                      "train_target_coverage": rooms_record["train_target_coverage"]}), flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=config["lr"])
    rng = np.random.default_rng(config["seed"])
    for epoch in range(1, config["epochs"] + 1):
        student.train()
        started = time.time()
        loss_sum, cos_sum, n_valid_sum, n_points, zero_valid_steps = 0., 0., 0, 0, 0
        grad_enc, grad_proj = [], []
        for step in range(config["steps_per_epoch"]):
            room_ids, indices, feats = [], [], []
            for _ in range(config["batch_size"]):
                room_id = train_rooms[int(rng.integers(len(train_rooms)))]
                sample_seed = int(rng.integers(2 ** 32))
                f, _, info = s3dis.make_sample(cache.get(room_id), n=config["num_points"], block=config["block_size"],
                                               voxel=config["voxel_size"], seed=sample_seed)
                room_ids.append(room_id)
                indices.append(info["indices"])
                feats.append(f)
            target, valid = _batch_targets(store, room_ids, indices)
            x = to_model_input(np.stack(feats)).to(device)
            target, valid = target.to(device), valid.to(device)
            n_valid = int(valid.sum())
            n_points += valid.numel()
            if n_valid == 0:
                # No teacher signal: skip before the forward pass, so neither Adam nor BatchNorm statistics move.
                zero_valid_steps += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss, cos = masked_cosine_loss(student(x), target, valid)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite distillation loss at epoch {epoch} step {step}")
            loss.backward()
            grad_enc.append(_grad_norm(student.encoder))
            grad_proj.append(_grad_norm(student.projection))
            if epoch == 1 and len(grad_enc) == 1 and not (grad_enc[0] > 0 and grad_proj[0] > 0):
                raise RuntimeError("Zero gradient in encoder or projection on the first update")
            opt.step()
            loss_sum += float(loss.detach()) * n_valid
            cos_sum += float(cos) * n_valid
            n_valid_sum += n_valid
            with (out / "steps.jsonl").open("a") as stream:
                stream.write(json.dumps({"epoch": epoch, "step": step, "kd_loss": float(loss.detach()),
                                         "valid_points": n_valid}) + "\n")
        state = {"model": student.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                 "config": config, "kind": config["kind"]}
        torch.save(state, out / "last.pt")
        save_encoder(out / "encoder.pt", student, config, {"epoch": epoch, "source": "last.pt"})
        row = {"epoch": epoch, "kd_loss": loss_sum / n_valid_sum if n_valid_sum else None,
               "train_cosine": cos_sum / n_valid_sum if n_valid_sum else None,
               "sampled_valid_fraction": n_valid_sum / n_points if n_points else None,
               "zero_valid_steps": zero_valid_steps,
               "grad_norm_encoder_mean": float(np.mean(grad_enc)) if grad_enc else 0.,
               "grad_norm_projection_mean": float(np.mean(grad_proj)) if grad_proj else 0.,
               "train_seconds": time.time() - started, "kind": config["kind"]}
        if monitor_rooms:
            row["monitor"] = monitor(student, cache, store, monitor_rooms, config, device)
        if row["kd_loss"] is not None and not math.isfinite(row["kd_loss"]):
            raise FloatingPointError("Nonfinite epoch loss")
        with (out / "epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
    write_json(out / "run.json", {"status": "complete", "kind": config["kind"], "mode": "distill",
                                  "params": count_parameters(student), "train_rooms": len(train_rooms),
                                  "encoder_checkpoint": str(out / "encoder.pt"),
                                  "encoder_sha256": sha256(out / "encoder.pt"), "epochs": config["epochs"]})
    return out


def run(config_path: Path, config: dict) -> Path:
    """Restore process-wide torch settings when embedded in tests or notebooks."""
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, torch.get_num_threads())
    try:
        return run_distillation(config_path, config)
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cudnn.benchmark = previous[2]
        torch.backends.cudnn.deterministic = previous[3]
        torch.set_num_threads(previous[4])
