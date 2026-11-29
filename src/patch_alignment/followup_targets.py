"""One pass over a room's registered views for two follow-up methods.

rgbd_guided  Joint-bilateral reweighting (Kopf et al. 2007; FeatUp 3.2) of the
             four DINO patches that the shared baseline cache interpolates.
             With the guidance switched off it is the baseline cache itself:
             bilinear grid_sample (align_corners=False, border), sum of raw
             view features, mean, final L2.
regions      SLIC superpixels per view (SLidR 3.2), the region of every
             visible point, and area-weighted DINO features per region.

Only arrays that already exist in the shared baseline cache are read: the
per-view geometry (point_ids, uv, camera_z), the saved DINO maps, and the
registered RGB and depth images named in views.json.
"""
import copy
from io import BytesIO
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from aligned_data.cache import AlignedTeacherCache
from aligned_data.config import object_sha256, sha256, write_json

EPS = 1e-6
INVALID_DEPTH_CODES = (0, 65535)
CHUNK = 65536

RGBD_POLICY = dict(
    version=1, method="rgbd_guided",
    base="shared baseline cache: bilinear grid_sample align_corners=False border; sum raw view features; mean; L2",
    guidance="w_p = b_p * exp(-|I(u)-I_p|^2/(2 sigma_rgb^2)) * exp(-(z-D_p)^2/(2 sigma_depth^2)); renormalized over the four patches",
    sigma_rgb=0.1, sigma_depth_m=0.2, rgb_scale="[0,1]",
    pixel_rgb="RGB at floor(u)", point_depth="point camera Z from the stored projection",
    patch_rgb="mean RGB of the token cell floor((x+0.5)*grid/W)",
    patch_depth="median valid depth of the token cell; codes 0 and 65535 invalid",
    missing_depth="depth factor omitted for that patch",
    fallback="bilinear weights when the guided weight sum is below 1e-12",
)
REGION_POLICY = dict(
    version=1, method="slic_regions",
    superpixels="skimage.segmentation.slic(n_segments=150, compactness=6, sigma=1.5, start_label=0) on the 2x2-mean image",
    reference="SLidR 3.2 superpixels (n_segments=150, compactness=6, sigma=3 at full resolution)",
    point_region="superpixel at floor(u/2)",
    region_feature="DINO tokens weighted by region-token overlap area, then L2",
    kept_regions="regions containing at least one visible point of that view",
)


def _read(path):
    data = Path(path).read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def cell_index(length, grid):
    """Token cell of each original pixel under the square PIL resize."""
    return np.clip(np.floor((np.arange(length) + 0.5) * grid / length).astype(np.int64), 0, grid - 1)


def patch_statistics(rgb, depth, grid):
    """Mean RGB and median valid depth of every token cell."""
    h, w = depth.shape
    cells = (cell_index(h, grid)[:, None] * grid + cell_index(w, grid)[None, :]).ravel()
    p = grid * grid
    count = np.bincount(cells, minlength=p).astype(np.float64)
    mean_rgb = np.stack([np.bincount(cells, weights=rgb[..., c].ravel(), minlength=p) for c in range(3)], 1)
    mean_rgb /= np.maximum(count, 1)[:, None]
    flat = depth.ravel()
    ok = np.isfinite(flat) & (flat > 0)
    keys, values = cells[ok], flat[ok]
    order = np.argsort(keys.astype(np.float64) * 256.0 + values, kind="stable")
    keys, values = keys[order], values[order]
    start = np.searchsorted(keys, np.arange(p), "left")
    stop = np.searchsorted(keys, np.arange(p), "right")
    m = stop - start
    median = np.full(p, np.nan)
    has = m > 0
    lo = start[has] + (m[has] - 1) // 2
    hi = start[has] + m[has] // 2
    median[has] = (values[lo] + values[hi]) / 2
    return mean_rgb.astype(np.float32), median.astype(np.float32)


def bilinear_corners(uv, wh, grid):
    """The four (cell, weight) pairs used by grid_sample(align_corners=False, border)."""
    w, h = wh
    gx = np.clip((uv[:, 0].astype(np.float64) + 0.5) / w * grid - 0.5, 0, grid - 1)
    gy = np.clip((uv[:, 1].astype(np.float64) + 0.5) / h * grid - 0.5, 0, grid - 1)
    x0, y0 = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, grid - 1), np.minimum(y0 + 1, grid - 1)
    wx, wy = gx - x0, gy - y0
    cells = np.stack([y0 * grid + x0, y0 * grid + x1, y1 * grid + x0, y1 * grid + x1], 1)
    weights = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], 1)
    return cells, weights


def guided_weights(cells, weights, pixel_rgb, point_z, patch_rgb, patch_depth, policy=RGBD_POLICY):
    color = np.sum((pixel_rgb[:, None, :] - patch_rgb[cells]) ** 2, axis=2)
    guide = np.exp(-color / (2 * policy["sigma_rgb"] ** 2))
    depth = patch_depth[cells]
    depth_term = np.exp(-(point_z[:, None] - depth) ** 2 / (2 * policy["sigma_depth_m"] ** 2))
    guide *= np.where(np.isfinite(depth), depth_term, 1.0)
    guided = weights * guide
    total = guided.sum(1, keepdims=True)
    fallback = total[:, 0] < 1e-12
    guided = np.where(fallback[:, None], weights, guided / np.maximum(total, 1e-300))
    return guided, fallback


def interpolate(feature_map, cells, weights, device):
    """sum_k F[:, cell_k] * w_k for every observation; returns CPU float32 (M, C)."""
    flat = feature_map.reshape(feature_map.shape[0], -1).T.contiguous()
    out = []
    for start in range(0, len(cells), CHUNK):
        c = torch.as_tensor(cells[start:start + CHUNK], device=device)
        w = torch.as_tensor(weights[start:start + CHUNK], dtype=torch.float32, device=device)
        value = flat[c[:, 0]] * w[:, 0, None]
        for k in range(1, 4):
            value += flat[c[:, k]] * w[:, k, None]
        out.append(value.cpu())
    return torch.cat(out) if out else torch.empty((0, feature_map.shape[0]))


def slic_regions(rgb):
    from skimage.segmentation import slic
    h, w = (rgb.shape[0] // 2) * 2, (rgb.shape[1] // 2) * 2
    small = rgb[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3))
    return slic(small, n_segments=150, compactness=6, sigma=1.5, start_label=0, channel_axis=-1).astype(np.int32)


def region_features(segments, feature_map, wh, grid):
    """Area-weighted token average for every superpixel (raw tokens, then L2)."""
    w, h = wh
    h2, w2 = segments.shape
    cy = np.clip(np.floor((2 * np.arange(h2) + 1) * grid / h).astype(np.int64), 0, grid - 1)
    cx = np.clip(np.floor((2 * np.arange(w2) + 1) * grid / w).astype(np.int64), 0, grid - 1)
    cells = (cy[:, None] * grid + cx[None, :]).ravel()
    r = int(segments.max()) + 1
    overlap = np.bincount(segments.ravel() * grid * grid + cells, minlength=r * grid * grid)
    overlap = overlap.reshape(r, grid * grid).astype(np.float64)
    tokens = feature_map.reshape(feature_map.shape[0], -1).T.astype(np.float64)
    features = overlap @ tokens / np.maximum(overlap.sum(1, keepdims=True), 1)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), EPS)


def process_room(base, room_cache, *, rgbd_dest=None, region_dest=None, device="cuda:0", identity=False, log=print):
    """Read every view once and write the requested follow-up artifacts."""
    base, room_cache = Path(base), Path(room_cache)
    baseline = AlignedTeacherCache(base, room_cache=room_cache)
    meta = baseline.metadata
    views = json.loads((base / "views.json").read_text())
    if sha256(base / "views.json") != meta.get("views_sha256"):
        raise ValueError("views.json differs from the baseline metadata")
    config = meta["config"]
    grid = config["image_size"] // config["patch_size"]
    n = baseline.num_points
    started = time.monotonic()
    sums = torch.zeros((n, 384), dtype=torch.float32) if rgbd_dest is not None else None
    counts = np.zeros(n, np.int64)
    fallbacks = 0
    xyz = np.load(room_cache / "xyz.npy", mmap_mode="r") if region_dest is not None else None
    obs_point, obs_region, region_view, region_feat, bbox = [], [], [], [], []
    regions_so_far = 0
    for v, row in enumerate(views):
        if row["view_id"] != v:
            raise ValueError("views.json must list view_id 0..V-1 in order")
        geometry, digest = _read(base / row["geometry"])
        if digest != row["geometry_sha256"]:
            raise ValueError(f"Geometry changed: {row['geometry']}")
        with np.load(BytesIO(geometry), allow_pickle=False) as match:
            ids, uv, z = match["point_ids"].astype(np.int64), match["uv"], match["camera_z"]
        fmap_bytes, digest = _read(base / row["feature_map"])
        if digest != row["feature_map_sha256"]:
            raise ValueError(f"Feature map changed: {row['feature_map']}")
        fmap = np.load(BytesIO(fmap_bytes), allow_pickle=False)
        if fmap.shape != (384, grid, grid):
            raise ValueError("Unexpected DINO map shape")
        rgb_bytes, digest = _read(row["rgb"])
        if digest != row["rgb_sha256"]:
            raise ValueError(f"RGB image changed: {row['rgb']}")
        with Image.open(BytesIO(rgb_bytes)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        wh = tuple(row["original_wh"])
        if rgb.shape != (wh[1], wh[0], 3):
            raise ValueError("RGB size differs from the recorded original size")
        if len(ids) and (np.any(np.diff(ids) <= 0)):
            raise ValueError("Geometry point IDs must be strictly increasing")
        if sums is not None and len(ids):
            cells, weights = bilinear_corners(uv, wh, grid)
            if not identity:
                depth_bytes, digest = _read(row["depth"])
                if digest != row["depth_sha256"]:
                    raise ValueError(f"Depth image changed: {row['depth']}")
                with Image.open(BytesIO(depth_bytes)) as image:
                    code = np.asarray(image, dtype=np.float64)
                depth = np.where(np.isin(code, INVALID_DEPTH_CODES), np.nan, code / config["depth_scale"])
                patch_rgb, patch_depth = patch_statistics(rgb, depth, grid)
                px = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, wh[0] - 1)
                py = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, wh[1] - 1)
                weights, fallback = guided_weights(cells, weights, rgb[py, px], z.astype(np.float64),
                                                   patch_rgb, patch_depth)
                fallbacks += int(fallback.sum())
            fmap_t = torch.from_numpy(fmap).to(device)
            sums.index_add_(0, torch.from_numpy(ids), interpolate(fmap_t, cells, weights, device))
            counts[ids] += 1
        if region_dest is not None:
            segments = slic_regions(rgb)
            if len(ids):
                h2, w2 = segments.shape
                sx = np.clip(np.floor(uv[:, 0] / 2).astype(np.int64), 0, w2 - 1)
                sy = np.clip(np.floor(uv[:, 1] / 2).astype(np.int64), 0, h2 - 1)
                labels = segments[sy, sx]
                used = np.unique(labels)
                features = region_features(segments, fmap, wh, grid)[used]
                obs_point.append(ids.astype(np.int32))
                obs_region.append((regions_so_far + np.searchsorted(used, labels)).astype(np.int32))
                region_view.append(np.full(len(used), v, np.int32))
                region_feat.append(features.astype(np.float16))
                regions_so_far += len(used)
                xy = np.asarray(xyz[ids, :2], dtype=np.float64)
                bbox.append([*xy.min(0), *xy.max(0)])
            else:
                obs_point.append(np.empty(0, np.int32)); obs_region.append(np.empty(0, np.int32))
                bbox.append([np.nan] * 4)
        if (v + 1) % 25 == 0 or v + 1 == len(views):
            log(json.dumps(dict(stage="followup-view", room_id=meta["room_id"], view=v + 1, total=len(views),
                                elapsed=round(time.monotonic() - started, 1))))
    result = {}
    if sums is not None:
        if not np.array_equal(counts, np.asarray(baseline.view_counts, np.int64)):
            raise ValueError("Observation counts differ from the shared baseline view_counts")
        result["rgbd"] = _write_rgbd(base, rgbd_dest, room_cache, baseline, sums, counts, fallbacks,
                                     identity, time.monotonic() - started)
    if region_dest is not None:
        result["regions"] = _write_regions(base, region_dest, baseline, obs_point, obs_region,
                                           region_view, region_feat, bbox, time.monotonic() - started)
    return result


def dense_targets(sums, counts):
    valid = counts > 0
    block = sums.numpy() / np.maximum(counts, 1)[:, None]
    norms = np.linalg.norm(block, axis=1)
    if np.any(valid & (~np.isfinite(norms) | (norms <= 1e-8))):
        raise ValueError("Observed point has zero or non-finite guided aggregate")
    block[~valid] = 0
    block[valid] /= norms[valid, None]
    return block.astype(np.float16), valid


def _write_rgbd(base, destination, room_cache, baseline, sums, counts, fallbacks, identity, seconds):
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    features, valid = dense_targets(sums, counts)
    for name, array in (("teacher_features", features), ("point_ids", np.arange(len(valid), dtype=np.int32)),
                        ("valid_mask", valid), ("view_counts", counts.astype(np.uint16))):
        np.save(destination / f"{name}.npy", array, allow_pickle=False)
    back = np.load(destination / "teacher_features.npy", mmap_mode="r")
    if not np.array_equal(np.asarray(back), features):
        raise ValueError("Read-back of guided targets differs")
    policy = dict(RGBD_POLICY, identity_guidance_off=bool(identity),
                  implementation_sha256=sha256(__file__))
    meta = copy.deepcopy(baseline.metadata)
    meta.update(patch_alignment=policy, base_metadata_sha256=sha256(Path(base) / "metadata.json"),
                base_cache_root=str(Path(base).resolve()), generator="patch_alignment.followup_targets.process_room",
                valid_points=int(valid.sum()), coverage=float(valid.mean()), seconds=seconds,
                bilinear_fallback_observations=int(fallbacks), stage_signature=object_sha256(policy),
                artifact_sha256={name: sha256(destination / name) for name in
                                 ("teacher_features.npy", "point_ids.npy", "valid_mask.npy", "view_counts.npy")})
    meta["config"]["output_root"] = str(destination.resolve())
    meta["config"]["aggregation"] = "patch-alignment:" + json.dumps(policy, sort_keys=True)
    meta["teacher"]["pixel_to_feature"] = "rgbd-guided four-patch bilinear; " + policy["guidance"]
    meta["config_sha256"] = object_sha256(meta["config"])
    labels = np.load(Path(room_cache) / "labels.npy", mmap_mode="r")
    for i, row in enumerate(meta.get("per_class_coverage", [])):
        row["valid"] = int(valid[labels == i].sum())
    write_json(destination / "metadata.json", meta)
    AlignedTeacherCache(destination, room_cache=room_cache).validate_artifacts()
    base_valid = np.asarray(baseline.valid_mask)
    write_json(destination / "verification.json", dict(
        status="PASS", room_id=meta["room_id"], num_points=baseline.num_points, num_views=meta["num_views"],
        valid_points=int(valid.sum()), coverage=float(valid.mean()), counts_match=True,
        valid_mask_matches_baseline=bool(np.array_equal(valid, base_valid)),
        metadata_sha256=sha256(destination / "metadata.json"),
        verification="view counts equal the baseline cache; float16 read-back equal; artifact/source hashes"))
    return meta


def _write_regions(base, destination, baseline, obs_point, obs_region, region_view, region_feat, bbox, seconds):
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    lengths = [len(x) for x in obs_point]
    arrays = dict(
        view_ptr=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        obs_point=np.concatenate(obs_point) if obs_point else np.empty(0, np.int32),
        obs_region=np.concatenate(obs_region) if obs_region else np.empty(0, np.int32),
        region_view=np.concatenate(region_view) if region_view else np.empty(0, np.int32),
        region_features=np.concatenate(region_feat) if region_feat else np.empty((0, 384), np.float16),
        view_bbox=np.asarray(bbox, np.float32).reshape(-1, 4),
    )
    r = len(arrays["region_view"])
    if len(arrays["obs_region"]) and (arrays["obs_region"].min() < 0 or arrays["obs_region"].max() >= r):
        raise ValueError("Region index out of range")
    for v in range(len(lengths)):
        s, e = arrays["view_ptr"][v], arrays["view_ptr"][v + 1]
        if e > s and not np.all(arrays["region_view"][arrays["obs_region"][s:e]] == v):
            raise ValueError("Observation region belongs to a different view")
    norms = np.linalg.norm(arrays["region_features"].astype(np.float32), axis=1)
    if r and np.max(np.abs(norms - 1)) > 1e-2:
        raise ValueError("Region features are not unit vectors")
    for name, array in arrays.items():
        np.save(destination / f"{name}.npy", array, allow_pickle=False)
    meta = dict(schema_version=1, room_id=baseline.room_id, num_points=baseline.num_points,
                num_views=len(lengths), num_regions=r, num_observations=int(arrays["view_ptr"][-1]),
                policy=dict(REGION_POLICY, implementation_sha256=sha256(__file__)),
                base_metadata_sha256=sha256(Path(base) / "metadata.json"), seconds=seconds,
                artifact_sha256={f"{name}.npy": sha256(destination / f"{name}.npy") for name in arrays})
    write_json(destination / "metadata.json", meta)
    write_json(destination / "verification.json", dict(
        status="PASS", room_id=baseline.room_id, metadata_sha256=sha256(destination / "metadata.json"),
        verification="region index range, per-view region ownership, unit region features, artifact hashes"))
    return meta


def seal_index(teacher_root, method):
    """Copy the complete baseline index with this method's verified room records."""
    teacher_root = Path(teacher_root)
    index = json.loads((teacher_root / "baseline/index.json").read_text())
    if index.get("complete") is not True:
        raise ValueError("Baseline index is incomplete")
    for row in index["rooms"]:
        if row["status"] != "VERIFIED":
            continue
        folder = teacher_root / method / row["room_id"]
        meta = json.loads((folder / "metadata.json").read_text())
        proof = json.loads((folder / "verification.json").read_text())
        if (proof.get("status") != "PASS" or proof.get("metadata_sha256") != sha256(folder / "metadata.json")
                or meta.get("base_metadata_sha256") != row["metadata_sha256"]
                or meta.get("patch_alignment", {}).get("identity_guidance_off")):
            raise ValueError(f"Invalid {method} room: {row['room_id']}")
        row.update(root=str(folder), valid_points=meta["valid_points"], coverage=meta["coverage"],
                   metadata_sha256=sha256(folder / "metadata.json"), verification_sha256=sha256(folder / "verification.json"))
    index["summary"]["valid_points"] = sum(r.get("valid_points", 0) for r in index["rooms"])
    write_json(teacher_root / method / "index.json", index)
    return index
