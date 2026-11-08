"""One-room geometry and teacher-cache generation."""
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

from .cache import AlignedTeacherCache
from .config import ARRAYS, object_sha256, sha256, validate_config, validate_geometry_device, write_json
from .geometry import project_visible, registered_extrinsic
from .registered import room_images
from .rooms import CLASSES
from .teacher import extract_map, load_teacher, sample_features, teacher_metadata


def _signature(config, features=False):
    keys = ["room_id", "room_cache", "registered_root", "split_path",
            "depth_scale", "depth_tolerance_m"]
    if features:
        keys += ["model_repo", "model_name", "image_size", "patch_size",
                 "feature_dim", "aggregation", "storage_dtype"]
    identity = {key: config.get(key) for key in keys}
    if config["room_id"].startswith("Area_5/"):
        identity["area5_projection"] = "ditr-f66d1da-extrinsic-right-correction-raw-xyz-v1"
    return object_sha256(identity)


def inputs(config):
    split_hash = None
    if config.get("split_path"):
        split = json.loads(Path(config["split_path"]).read_text())
        train = split.get("train_pool", split.get("train"))
        if not isinstance(train, list) or config["room_id"] not in train:
            raise ValueError("Room must belong to the supplied training split")
        if config["room_id"] in split.get("val", []) + split.get("test", []):
            raise ValueError("Room overlaps validation/test")
        split_hash = sha256(config["split_path"])
    root = Path(config["room_cache"])
    metadata_path = root / "metadata.json"
    meta = json.loads(metadata_path.read_text())
    if meta.get("source", {}).get("room_id") != config["room_id"]:
        raise ValueError("Source room metadata identity differs")
    hashes = {name: sha256(root / name) for name in ARRAYS}
    if meta.get("cache_sha256") != hashes:
        raise ValueError("Source room array SHA256 mismatch")
    xyz = np.load(root / "xyz.npy", mmap_mode="r", allow_pickle=False)
    n = meta.get("num_points")
    if type(n) is not int or not 0 < n <= np.iinfo(np.int32).max:
        raise ValueError("Room num_points must be a positive int32-sized integer")
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid source XYZ array")
    for filename, shape in (("rgb.npy", (n, 3)), ("labels.npy", (n,)), ("instance.npy", (n,))):
        if np.load(root / filename, mmap_mode="r", allow_pickle=False).shape != shape:
            raise ValueError(f"Invalid source {filename} shape")
    images = room_images(config["registered_root"], config["room_id"])
    if not images:
        raise ValueError(f"No registered RGB views for {config['room_id']}")
    if len(images) > np.iinfo(np.uint16).max:
        raise ValueError("Too many registered views for uint16 view_counts")
    source = dict(source_room_sha256=hashes, source_metadata_sha256=sha256(metadata_path),
                  split_sha256=split_hash)
    return xyz, images, source, meta


def geometry_for(xyz, image, config, projector=None):
    raw = image.parents[1]
    depth_path = raw / "depth" / image.name.replace("_domain_rgb.png", "_domain_depth.png")
    pose_path = raw / "pose" / image.name.replace("_domain_rgb.png", "_domain_pose.json")
    pose = json.loads(pose_path.read_text())
    with Image.open(depth_path) as image_depth:
        depth = np.asarray(image_depth, dtype=np.float64) / config["depth_scale"]
    if depth.ndim != 2:
        raise ValueError("Depth image must be single-channel")
    with Image.open(image) as rgb:
        if rgb.size != (depth.shape[1], depth.shape[0]):
            raise ValueError("RGB and depth image dimensions differ")
    extrinsic = registered_extrinsic(pose["camera_rt_matrix"], image.parents[2].name)
    if projector is None:
        match = project_visible(xyz, extrinsic, pose["camera_k_matrix"],
                                depth, config["depth_tolerance_m"])
    else:
        match = projector.project_visible(extrinsic, pose["camera_k_matrix"],
                                          depth, config["depth_tolerance_m"])
    return match, dict(rgb=str(image), depth=str(depth_path), pose=str(pose_path),
                       rgb_sha256=sha256(image), depth_sha256=sha256(depth_path),
                       pose_sha256=sha256(pose_path), original_wh=[depth.shape[1], depth.shape[0]])


def _saved_geometry(config, xyz, images, source):
    output = Path(config["output_root"])
    manifest = json.loads((output / "geometry.json").read_text())
    if (manifest.get("status") != "COMPLETE" or manifest.get("schema_version") != 1
            or manifest.get("stage_signature") != _signature(config)
            or manifest.get("num_points") != len(xyz)
            or manifest.get("room_id") != config["room_id"]):
        raise ValueError("Saved geometry belongs to a different configuration")
    if any(manifest.get(key) != value for key, value in source.items()):
        raise ValueError("Saved geometry source hashes differ")
    views = manifest.get("views", [])
    if [row.get("rgb") for row in views] != [str(image) for image in images]:
        raise ValueError("Registered view list changed after geometry generation")
    for row in views:
        for domain in ("rgb", "depth", "pose"):
            if sha256(row[domain]) != row[domain + "_sha256"]:
                raise ValueError(f"Registered {domain} source changed")
        if sha256(output / row["geometry"]) != row["geometry_sha256"]:
            raise ValueError("Saved correspondence file SHA256 mismatch")
    return manifest


def _save_cuda_geometry(path, match):
    """Write standard NPZ arrays with fast lossless compression."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in match.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)


def build_geometry(config):
    config = validate_config(config)
    xyz, images, source, _ = inputs(config)
    output = Path(config["output_root"])
    if (output / "geometry.json").exists():
        return _saved_geometry(config, xyz, images, source)
    if (output / "metadata.json").exists():
        raise FileExistsError("Existing dense cache has no geometry-stage manifest; use a fresh output_root")
    projector = None
    if config.get("geometry_device", "cpu") != "cpu":
        validate_geometry_device(config["geometry_device"], check_available=True)
        from .geometry_cuda import CudaRoomProjector
        projector = CudaRoomProjector(xyz, config["geometry_device"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "GEOMETRY_STARTED.json").open("x") as stream:
        json.dump(dict(config=config, started_unix=time.time()), stream)
    geometry_dir = output / "geometry"
    geometry_dir.mkdir(exist_ok=False)
    started = time.monotonic()
    views = []
    print(json.dumps(dict(stage="geometry_start", room_id=config["room_id"],
                          geometry_device=config.get("geometry_device", "cpu"), total=len(images))), flush=True)
    for i, image in enumerate(images):
        match, raw = geometry_for(xyz, image, config, projector=projector)
        path = geometry_dir / f"{i:05d}.npz"
        if projector is None:
            np.savez_compressed(path, **match)
        else:
            _save_cuda_geometry(path, match)
        errors = match["depth_error"]
        row = dict(view_id=i, geometry=str(path.relative_to(output)),
                   geometry_sha256=sha256(path), visible_points=len(match["point_ids"]),
                   frustum_points=int(match["frustum_count"]),
                   valid_depth_points=int(match["valid_depth_count"]),
                   median_depth_error_m=float(np.median(errors)) if len(errors) else None,
                   p99_depth_error_m=float(np.quantile(errors, .99)) if len(errors) else None,
                   **raw)
        views.append(row)
        print(json.dumps(dict(stage="geometry", view=i + 1, total=len(images),
                              visible_points=row["visible_points"])), flush=True)
    fallback_count = projector.fallback_count if projector is not None else None
    del projector  # Release room tensors before the teacher feature stage.
    manifest = dict(schema_version=1, status="COMPLETE", room_id=config["room_id"],
                    num_points=len(xyz), stage_signature=_signature(config),
                    config=config, views=views, seconds=time.monotonic() - started, **source)
    if fallback_count is not None:
        manifest["cpu_fallback_views"] = fallback_count
    write_json(output / "geometry.json", manifest)
    return manifest


def _validate_match(match, row, n):
    ids, uv = match["point_ids"], match["uv"]
    if ids.dtype != np.int32 or ids.ndim != 1 or len(ids) != row["visible_points"]:
        raise ValueError("Invalid correspondence point IDs")
    if np.any(ids < 0) or np.any(ids >= n) or np.any(np.diff(ids.astype(np.int64)) <= 0):
        raise ValueError("Correspondence IDs must be unique sorted room row indices")
    if uv.shape != (len(ids), 2) or not np.isfinite(uv).all():
        raise ValueError("Invalid correspondence pixel coordinates")
    if np.any(uv < 0) or np.any(uv >= row["original_wh"]):
        raise ValueError("Correspondence pixel outside the registered image")
    return ids, uv


def _reuse_feature_cache(config, output, geometry_hash):
    """Validate an existing feature cache before returning its metadata."""
    cache = AlignedTeacherCache(output, room_cache=config["room_cache"])
    if (cache.metadata.get("stage_signature") != _signature(config, features=True)
            or cache.metadata.get("geometry_manifest_sha256") != geometry_hash):
        raise ValueError("Existing teacher cache belongs to a different configuration")
    cache.validate_artifacts()
    if sha256(output / "views.json") != cache.metadata.get("views_sha256"):
        raise ValueError("Existing teacher cache views.json SHA256 mismatch")
    for row in json.loads((output / "views.json").read_text()):
        if sha256(output / row["feature_map"]) != row["feature_map_sha256"]:
            raise ValueError("Existing teacher feature map SHA256 mismatch")
    return cache.metadata


def _write_dense_targets(output, sums, counts, chunk_points):
    """Write mean-then-L2 targets and their original-row lookup arrays."""
    n, channels = sums.shape
    valid = counts > 0
    features = np.lib.format.open_memmap(output / "teacher_features.npy", mode="w+",
                                         dtype=np.float16, shape=(n, channels))
    for start in range(0, n, chunk_points):
        stop = min(n, start + chunk_points)
        keep = valid[start:stop]
        block = sums[start:stop] / np.maximum(counts[start:stop, None], 1)
        norms = np.linalg.norm(block, axis=1)
        if np.any(keep & (~np.isfinite(norms) | (norms <= 1e-8))):
            raise ValueError("Observed point has zero or non-finite teacher aggregate")
        block[~keep] = 0
        block[keep] /= norms[keep, None]
        features[start:stop] = block
    features.flush()
    del features
    for name, array in (("point_ids", np.arange(n, dtype=np.int32)),
                        ("valid_mask", valid), ("view_counts", counts)):
        np.save(output / f"{name}.npy", array, allow_pickle=False)
    return valid


def build_features(config):
    """Read completed geometry, extract feature maps, and aggregate point targets."""
    config = validate_config(config)
    xyz, images, source, room_meta = inputs(config)
    output = Path(config["output_root"])
    geometry = _saved_geometry(config, xyz, images, source)
    geometry_hash = sha256(output / "geometry.json")
    if (output / "metadata.json").exists():
        return _reuse_feature_cache(config, output, geometry_hash)
    for name in ("feature_maps", "teacher_features.npy", "point_ids.npy",
                 "valid_mask.npy", "view_counts.npy", "views.json"):
        if (output / name).exists():
            raise FileExistsError(f"Incomplete teacher stage contains {name}; use a fresh output_root")
    with (output / "FEATURES_STARTED.json").open("x") as stream:
        json.dump(dict(config=config, started_unix=time.time()), stream)
    maps = output / "feature_maps"
    maps.mkdir(exist_ok=False)
    started = time.monotonic()
    n, channels = len(xyz), config["feature_dim"]
    sums = np.zeros((n, channels), dtype=np.float32)
    counts = np.zeros(n, dtype=np.uint16)
    model = load_teacher(config)
    teacher = teacher_metadata(model, config)
    if teacher["requires_grad"] or not teacher["eval_mode"]:
        raise ValueError("Teacher must be frozen and in eval mode")
    views = []
    for row in geometry["views"]:
        with np.load(output / row["geometry"], allow_pickle=False) as match:
            ids, uv = _validate_match(match, row, n)
        feature_map, wh = extract_map(model, row["rgb"], config)
        if list(wh) != row["original_wh"]:
            raise ValueError("Teacher RGB dimensions differ from geometry")
        path = maps / f"{row['view_id']:05d}.npy"
        np.save(path, feature_map[0].float().cpu().numpy(), allow_pickle=False)
        for offset in range(0, len(ids), config["chunk_points"]):
            sl = slice(offset, offset + config["chunk_points"])
            sums[ids[sl]] += sample_features(feature_map, uv[sl], wh).cpu().numpy()
        counts[ids] += 1
        views.append(dict(row, feature_map=str(path.relative_to(output)),
                          feature_map_sha256=sha256(path)))
        print(json.dumps(dict(stage="features", view=row["view_id"] + 1,
                              total=len(images), visible_points=len(ids))), flush=True)
    valid = _write_dense_targets(output, sums, counts, config["chunk_points"])
    del sums
    write_json(output / "views.json", views)
    labels = np.load(Path(config["room_cache"]) / "labels.npy", mmap_mode="r", allow_pickle=False)
    classes = room_meta.get("class_names", CLASSES)
    coverage = [dict(class_name=name, total=int((labels == i).sum()),
                     valid=int(valid[labels == i].sum())) for i, name in enumerate(classes)]
    metadata = dict(schema_version=1, status="BUILT_UNVERIFIED", room_id=config["room_id"],
                    num_points=n, feature_dim=channels, num_views=len(images),
                    valid_points=int(valid.sum()), coverage=float(valid.mean()),
                    per_class_coverage=coverage, config=config, config_sha256=object_sha256(config),
                    stage_signature=_signature(config, features=True),
                    geometry_manifest_sha256=geometry_hash, teacher=teacher,
                    artifact_sha256={name: sha256(output / name) for name in
                        ("teacher_features.npy", "point_ids.npy", "view_counts.npy", "valid_mask.npy")},
                    views_sha256=sha256(output / "views.json"),
                    seconds=time.monotonic() - started, **source)
    write_json(output / "metadata.json", metadata)
    return metadata


def build(config):
    build_geometry(config)
    return build_features(config)
