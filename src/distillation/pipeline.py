"""Teacher-feature extraction and teacher-target construction over manifest rooms."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from baseline.common import sha256, write_json
from baseline.data import CachedRooms, manifest_path
from distillation import stanford2d3ds as s2d
from distillation.config import manifest_kind
from distillation.targets import TargetStore, build_room_targets, save_room_targets
from distillation.teacher import DinoV2Teacher, Preprocess, load_room_features, save_room_features, teacher_metadata


def manifest_rooms(config: dict) -> tuple[dict, list[str]]:
    manifest = json.loads(manifest_path(config).read_text())
    for key in ("split_seed", "val_fraction"):
        if manifest[key] != config[key]:
            raise ValueError(f"Config/manifest mismatch: {key}")
    if manifest["kind"] != manifest_kind(config):
        raise ValueError("Config kind does not match the prepared room cache")
    rooms = [r for split in config["splits"] for r in manifest[split] if r.split("/")[0] in config["areas"]]
    return manifest, rooms


def room_views(config: dict, rooms: list[str]) -> tuple[dict[str, list[s2d.View]], dict]:
    """Same-room candidate views for each S3DIS room id, keyed by the 2D-3D-S room name."""
    found, reports = {}, {}
    for area in sorted({r.split("/")[0] for r in rooms}):
        area_dir = Path(config["stanford2d3ds_root"]) / f"area_{area.split('_')[1]}"
        by_room, report = s2d.list_views(area_dir)
        reports[area] = {**report, "image_rooms_without_s3dis_room": sorted(
            set(by_room) - {r.split("/")[1] for r in rooms if r.startswith(area + "/")})}
        for room_id in rooms:
            if room_id.startswith(area + "/") and room_id.split("/")[1] in by_room:
                found[room_id] = by_room[room_id.split("/")[1]]
    reports["s3dis_rooms_without_views"] = [r for r in rooms if r not in found]
    return found, reports


def extract_features(config: dict, backbone: torch.nn.Module | None = None, check_determinism: bool = True,
                     log=print) -> dict:
    """Run the frozen teacher over every view of the selected rooms; existing room caches are kept."""
    _, rooms = manifest_rooms(config)
    views, reports = room_views(config, rooms)
    device = torch.device(config["device"])
    pre = Preprocess(image_size=config["image_size"])
    teacher = DinoV2Teacher(backbone, pre, amp=config["amp"]).to(device)
    meta = teacher_metadata(teacher)
    if any(p.requires_grad for p in teacher.parameters()) or any(m.training for m in teacher.modules()):
        raise RuntimeError("teacher must be frozen and in eval mode")
    before = sum(float(p.double().sum()) for p in teacher.parameters())
    root = Path(config["feature_root"])
    summary = {"rooms": {}, "teacher": meta, "view_reports": reports, "determinism_checked": False}
    started = time.time()
    for room_id, room_views_ in views.items():
        if (root / "rooms" / room_id / "views.json").is_file():
            cached = json.loads((root / "rooms" / room_id / "views.json").read_text())["teacher"]
            for key in ("hub_model", "preprocess"):
                if cached[key] != meta[key]:
                    raise ValueError(f"{room_id}: cached features used another teacher {key}; use a fresh feature_root")
            summary["rooms"][room_id] = {"views": len(room_views_), "status": "cached"}
            continue
        feats, hws = [], []
        for start in range(0, len(room_views_), config["batch_size"]):
            chunk = room_views_[start:start + config["batch_size"]]
            images = [s2d.load_rgb(v.rgb) for v in chunk]
            hws.extend(im.shape[:2] for im in images)
            x = torch.stack([pre.image_to_tensor(im) for im in images]).to(device)
            out = teacher(x)
            if check_determinism and not summary["determinism_checked"]:
                if not torch.equal(out, teacher(x)):
                    raise RuntimeError("teacher features differ between two identical eval passes")
                summary["determinism_checked"] = True
            if not torch.isfinite(out).all():
                raise FloatingPointError(f"{room_id}: nonfinite teacher features")
            feats.append(out.half().cpu().numpy())
        save_room_features(root, room_id, [v.view_id for v in room_views_], np.concatenate(feats), hws, meta)
        summary["rooms"][room_id] = {"views": len(room_views_), "status": "extracted"}
        log(f"features {room_id}: {len(room_views_)} views, grid {pre.grid}x{pre.grid}")
    after = sum(float(p.double().sum()) for p in teacher.parameters())
    summary.update({"teacher_parameters_unchanged": before == after, "seconds": time.time() - started,
                    "feature_shape_per_view": [meta["feature_dim"], pre.grid, pre.grid]})
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / f"extract-summary-{time.strftime('%Y%m%dT%H%M%S')}.json", summary)
    return summary



POLICY_FIELDS = ("view_selection", "reliability", "max_views", "consistency_min_cosine", "selection_seed")
POLICY_DEFAULTS = {"view_selection": "all", "reliability": "none", "max_views": None,
                   "consistency_min_cosine": 0.5}


def requested_target_identity(config: dict) -> dict:
    """Settings that must match a target cache, including the baseline defaults."""
    identity = {key: config[key] for key in (
        "camera_convention", "depth_tolerance_m", "candidate_views", "patch_assignment",
        "aggregation", "image_size")}
    for key in POLICY_FIELDS:
        if key == "selection_seed":
            identity[key] = config.get("selection_seed", config.get("split_seed", 0))
        else:
            identity[key] = config.get(key, POLICY_DEFAULTS[key])
    return identity


def cached_target_identity(cached: dict, requested: dict) -> dict:
    """Read a cache policy. Fields absent from a legacy baseline cache use the baseline defaults."""
    built = {}
    for key, value in requested.items():
        if key == "image_size":
            built[key] = cached["teacher"]["preprocess"]["image_size"]
        elif key in cached:
            built[key] = cached[key]
        elif key == "selection_seed" and cached.get("view_selection", "all") == "all":
            built[key] = value
        elif key in POLICY_DEFAULTS:
            built[key] = POLICY_DEFAULTS[key]
        else:
            built[key] = None
    return built


def build_targets(config: dict, keep_observations: bool = True, log=print) -> dict:
    """Per-room targets for every room with cached features; existing room targets are kept."""
    _, rooms = manifest_rooms(config)
    views, _ = room_views(config, rooms)
    cache = CachedRooms(Path(config["cache_root"]))
    pre = Preprocess(image_size=config["image_size"])
    feature_root, target_root = Path(config["feature_root"]), Path(config["target_root"])
    from distillation.p2 import is_baseline_policy
    identity = requested_target_identity(config)
    summary = {"rooms": {}, "missing_features": [], "config": identity}
    started = time.time()
    for room_id in rooms:
        if (target_root / "rooms" / room_id / "metadata.json").is_file():
            cached = json.loads((target_root / "rooms" / room_id / "metadata.json").read_text())
            current = identity
            built = cached_target_identity(cached, current)
            if built != current:
                raise ValueError(f"{room_id}: cached targets were built with {built}, config asks {current}; "
                                 "use a fresh target_root")
            summary["rooms"][room_id] = cached["stats"]
            continue
        if not (feature_root / "rooms" / room_id / "views.json").is_file():
            summary["missing_features"].append(room_id)
            continue
        features, fmeta = load_room_features(feature_root, room_id)
        if fmeta["teacher"]["preprocess"]["image_size"] != pre.image_size:
            raise ValueError(f"{room_id}: features were extracted at another image size")
        by_id = {v.view_id: v for v in views[room_id]}
        ordered = [by_id[i] for i in fmeta["view_ids"]]

        def cameras():
            for view, hw in zip(ordered, fmeta["image_hw"]):
                pose = s2d.load_pose(view.pose)
                depth = s2d.load_depth(view.depth)
                if list(depth.shape) != hw:
                    raise ValueError(f"{view.view_id}: depth {depth.shape} differs from RGB {hw}")
                yield pose["K"], pose["RT"], depth

        room = cache.get(room_id)
        policy = {key: config[key] for key in (
            "candidate_views", "patch_assignment", "view_selection", "reliability", "aggregation",
            "max_views", "consistency_min_cosine", "selection_seed")}
        result = build_room_targets(np.asarray(room.xyz), cameras(), features, pre, config["camera_convention"],
                                    config["depth_tolerance_m"], config["device"], keep_observations, policy)
        room_meta = json.loads((Path(config["cache_root"]) / "rooms" / room_id / "metadata.json").read_text())
        meta = {"kind": config["kind"], "teacher": fmeta["teacher"], "view_ids": fmeta["view_ids"],
                "image_hw": fmeta["image_hw"], "features_sha256": fmeta["features_sha256"],
                "camera_convention": config["camera_convention"], "depth_tolerance_m": config["depth_tolerance_m"],
                "candidate_views": config["candidate_views"], "patch_assignment": config["patch_assignment"],
                "aggregation": config["aggregation"],
                **{key: identity[key] for key in POLICY_FIELDS},
                "labels_used": False, "s3dis_xyz_sha256": room_meta["cache_sha256"]["xyz.npy"],
                "point_index_definition": "row i = raw point i of the S3DIS room cache (annotation-file concatenation order)",
                "observation_fields": "obs_point/obs_view/obs_uv(u=col,v=row px)/obs_patch(row,col) per valid point-view pair"}
        save_room_targets(target_root, room_id, result, meta)
        summary["rooms"][room_id] = result["stats"]
        s = result["stats"]
        peak = ""
        if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
            # Rooms differ in size, so cached blocks of earlier rooms cannot be reused; release them per room.
            dev = torch.device(config["device"])
            peak = f", peak allocated {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.2f} GiB"
            del result
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        log(f"targets {room_id}: coverage {s['coverage']:.3f}, views/point {s['views_per_valid_point_mean']:.2f}{peak}")
    store = TargetStore(target_root, Path(config["cache_root"]))
    for room_id in summary["rooms"]:
        store.get(room_id)  # alignment and hash check of every written room
    stats = list(summary["rooms"].values())
    total = sum(s["num_points"] for s in stats)
    summary["overall"] = {"rooms": len(stats), "num_points": total,
                          "valid_points": sum(s["valid_points"] for s in stats),
                          "coverage": sum(s["valid_points"] for s in stats) / total if total else None,
                          "seconds": time.time() - started}
    target_root.mkdir(parents=True, exist_ok=True)
    write_json(target_root / f"build-summary-{time.strftime('%Y%m%dT%H%M%S')}.json", summary)
    return summary
