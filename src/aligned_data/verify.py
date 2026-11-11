"""Validate dense arrays and independently recompute sampled point targets."""
import json
from pathlib import Path
import time

import numpy as np

from .cache import AlignedTeacherCache
from .config import sha256, write_json


def numpy_bilinear(feature_map, uv, wh):
    """Independent CPU reference using patch-index coordinates."""
    _, height, width = feature_map.shape
    xy = (uv.astype(np.float64) + .5) / np.asarray(wh) * [width, height] - .5
    xy = np.clip(xy, [0, 0], [width - 1, height - 1])
    lo = np.floor(xy).astype(np.int64)
    hi = np.minimum(lo + 1, [width - 1, height - 1])
    wx, wy = (xy - lo).T
    return (feature_map[:, lo[:, 1], lo[:, 0]].T * ((1 - wx) * (1 - wy))[:, None]
            + feature_map[:, lo[:, 1], hi[:, 0]].T * (wx * (1 - wy))[:, None]
            + feature_map[:, hi[:, 1], lo[:, 0]].T * ((1 - wx) * wy)[:, None]
            + feature_map[:, hi[:, 1], hi[:, 0]].T * (wx * wy)[:, None])


def verify_cache(cache_root, room_cache, *, sample_points=128, write_report=True):
    if type(sample_points) is not int or sample_points < 1:
        raise ValueError("sample_points must be a positive integer")
    started = time.monotonic()
    root = Path(cache_root)
    cache = AlignedTeacherCache(root, room_cache=room_cache)
    meta = cache.metadata
    max_norm_error = cache.validate_artifacts()
    if sha256(root / "views.json") != meta.get("views_sha256"):
        raise ValueError("views.json SHA256 mismatch")
    views = json.loads((root / "views.json").read_text())
    if len(views) != meta.get("num_views") or len(views) > np.iinfo(np.uint16).max:
        raise ValueError("View count differs from metadata or overflows uint16")
    valid = np.asarray(cache.valid_mask)
    visible = np.flatnonzero(valid)
    selected = np.sort(np.random.default_rng(0).choice(
        visible, min(sample_points, len(visible)), replace=False))
    sums = np.zeros((len(selected), cache.feature_dim), dtype=np.float64)
    selected_counts = np.zeros(len(selected), dtype=np.uint32)
    all_counts = np.zeros(cache.num_points, dtype=np.uint32)
    config = meta.get("config", {})
    grid = config.get("image_size", 518) // config.get("patch_size", 14)
    tolerance = config.get("depth_tolerance_m", .2)
    for i, row in enumerate(views):
        if row.get("view_id") != i:
            raise ValueError("views.json must preserve consecutive sorted view IDs")
        for kind in ("geometry", "feature_map"):
            path = (root / row[kind]).resolve()
            if not path.is_relative_to(root.resolve()) or sha256(path) != row[kind + "_sha256"]:
                raise ValueError(f"{kind} path or SHA256 mismatch")
        with np.load(root / row["geometry"], allow_pickle=False) as match:
            ids, uv = match["point_ids"], match["uv"]
            if ids.dtype != np.int32 or ids.ndim != 1 or len(ids) != row["visible_points"]:
                raise ValueError("Invalid geometry point IDs")
            if np.any(ids < 0) or np.any(ids >= cache.num_points) or np.any(np.diff(ids.astype(np.int64)) <= 0):
                raise ValueError("Geometry point IDs must be sorted unique room rows")
            wh = np.asarray(row["original_wh"])
            if wh.shape != (2,) or not np.isfinite(wh).all() or np.any(wh <= 0):
                raise ValueError("Invalid registered image dimensions")
            if uv.shape != (len(ids), 2) or not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv >= wh):
                raise ValueError("Invalid geometry pixels")
            errors = match["depth_error"]
            camera_z = match["camera_z"]
            if (errors.shape != ids.shape or not np.isfinite(errors).all()
                    or np.any(errors < 0) or np.any(errors > tolerance + 1e-6)):
                raise ValueError("Geometry depth errors violate visibility threshold")
            if camera_z.shape != ids.shape or not np.isfinite(camera_z).all() or np.any(camera_z <= 0):
                raise ValueError("Visible points must have positive finite camera Z")
            all_counts[ids] += 1
            _, a, b = np.intersect1d(selected, ids, assume_unique=True, return_indices=True)
            feature_map = np.load(root / row["feature_map"], mmap_mode="r", allow_pickle=False)
            if feature_map.shape != (cache.feature_dim, grid, grid) or feature_map.dtype != np.float32:
                raise ValueError("Unexpected feature-map shape or dtype")
            if not np.isfinite(feature_map).all():
                raise ValueError("Feature map contains non-finite values")
            if len(a):
                sums[a] += numpy_bilinear(feature_map, uv[b], wh)
                selected_counts[a] += 1
    if not np.array_equal(all_counts, cache.view_counts) or not np.array_equal(valid, all_counts > 0):
        raise ValueError("Geometry view counts do not match dense cache")
    if not np.array_equal(selected_counts, all_counts[selected]):
        raise ValueError("Sampled point counts differ")
    max_error = min_cosine = None
    if len(selected):
        expected = sums / selected_counts[:, None]
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        actual = cache.gather(selected)["teacher_features"]
        max_error = float(np.max(np.abs(expected - actual)))
        cosine = np.sum(expected * actual, axis=1) / np.linalg.norm(actual, axis=1)
        min_cosine = float(cosine.min())
        if not np.isfinite(expected).all() or max_error >= .001 or min_cosine <= .99999:
            raise ValueError("Independent feature aggregation disagrees with teacher targets")
    if (meta.get("valid_points") != int(valid.sum())
            or not np.isclose(meta.get("coverage", -1), float(valid.mean()) if len(valid) else 0)):
        raise ValueError("Coverage metadata differs from stored masks")
    result = dict(status="PASS", room_id=cache.room_id, num_points=cache.num_points,
                  num_views=len(views), valid_points=int(valid.sum()),
                  coverage=float(valid.mean()) if len(valid) else 0,
                  norm_max_error=max_norm_error, independent_points=len(selected),
                  independent_max_error=max_error, independent_min_cosine=min_cosine,
                  counts_match=True, metadata_sha256=sha256(root / "metadata.json"),
                  seconds=time.monotonic() - started)
    if write_report:
        write_json(root / "verification.json", result)
    return result
