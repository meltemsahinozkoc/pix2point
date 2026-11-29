"""SLidR-faithful superpixel caches for the region-contrast method.

Follows the official SLidR code (valeoai/SLidR):
  superpixel_segmenter.py  slic(im, n_segments=150, compactness=6, sigma=3.0, start_label=0)
                           on the full-resolution camera image, no resizing.
  model/image_model.py     DinoVitFeatureExtractor: tokens upsampled by patch_size with
                           nn.Upsample(mode="bilinear", align_corners=True); features
                           L2-normalized per pixel when normalize_features=True (config).
  lightning_trainer.py     loss_superpixels_average: per-superpixel mean of the (normalized)
                           pixel features, no renormalization; superpixels without points dropped.
Our adaptation: the DINO map is the shared 518x518 teacher map (37x37 tokens); a 518-grid
pixel takes the superpixel of the original pixel it came from under the square resize.
"""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from aligned_data.cache import AlignedTeacherCache
from aligned_data.config import sha256, write_json

POLICY = dict(
    version=2, method="slidr_superpixels",
    superpixels="skimage slic(uint8 RGB, n_segments=150, compactness=6, sigma=3.0, start_label=0), full resolution",
    pixel_features="DINO tokens upsampled x14 bilinear align_corners=True, L2 per pixel",
    region_feature="mean of normalized pixel features inside the superpixel, no renormalization",
    grid_to_superpixel="518-grid pixel c -> original pixel floor((c+0.5)*W/518)",
    point_region="superpixel at floor(u)",
    kept_regions="superpixels containing at least one visible point of that view",
    source="valeoai/SLidR superpixel_segmenter.py, model/image_model.py, pretrain/lightning_trainer.py",
)


def _read(path):
    data = Path(path).read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def superpixels(rgb_uint8):
    from skimage.segmentation import slic
    return slic(rgb_uint8, n_segments=150, compactness=6, sigma=3.0, start_label=0).astype(np.int32)


@torch.inference_mode()
def superpixel_features(segments, feature_map, device, patch=14):
    """Mean of L2-normalized, bilinearly upsampled DINO pixels for every superpixel."""
    c, g, _ = feature_map.shape
    size = g * patch
    h, w = segments.shape
    rows = np.clip(np.floor((np.arange(size) + 0.5) * h / size).astype(np.int64), 0, h - 1)
    cols = np.clip(np.floor((np.arange(size) + 0.5) * w / size).astype(np.int64), 0, w - 1)
    labels = torch.as_tensor(segments[rows][:, cols].reshape(-1), device=device)
    x = torch.as_tensor(feature_map, device=device)[None]
    x = F.interpolate(x, scale_factor=patch, mode="bilinear", align_corners=True)[0]
    x = F.normalize(x, p=2, dim=0).reshape(c, -1).T
    r = int(segments.max()) + 1
    sums = torch.zeros((r, c), device=device).index_add_(0, labels, x)
    counts = torch.bincount(labels, minlength=r).clamp_min(1)
    return (sums / counts[:, None]).cpu().numpy()


def process_regions(base, room_cache, destination, *, device="cuda:0", log=print):
    base, room_cache, destination = Path(base), Path(room_cache), Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {destination}")
    baseline = AlignedTeacherCache(base, room_cache=room_cache)
    meta = baseline.metadata
    views = json.loads((base / "views.json").read_text())
    if sha256(base / "views.json") != meta.get("views_sha256"):
        raise ValueError("views.json differs from the baseline metadata")
    patch = meta["config"]["patch_size"]
    xyz = np.asarray(np.load(room_cache / "xyz.npy", mmap_mode="r")[:, :2], dtype=np.float64)
    started = time.monotonic()
    obs_point, obs_region, region_view, region_feat, bbox = [], [], [], [], []
    total = 0
    for v, row in enumerate(views):
        if row["view_id"] != v:
            raise ValueError("views.json must list view_id 0..V-1 in order")
        geometry, digest = _read(base / row["geometry"])
        if digest != row["geometry_sha256"]:
            raise ValueError(f"Geometry changed: {row['geometry']}")
        with np.load(BytesIO(geometry), allow_pickle=False) as match:
            ids, uv = match["point_ids"].astype(np.int64), match["uv"]
        if len(ids) == 0:
            obs_point.append(np.empty(0, np.int32)); obs_region.append(np.empty(0, np.int32))
            bbox.append([np.nan] * 4)
            continue
        fmap_bytes, digest = _read(base / row["feature_map"])
        if digest != row["feature_map_sha256"]:
            raise ValueError(f"Feature map changed: {row['feature_map']}")
        fmap = np.load(BytesIO(fmap_bytes), allow_pickle=False)
        rgb_bytes, digest = _read(row["rgb"])
        if digest != row["rgb_sha256"]:
            raise ValueError(f"RGB image changed: {row['rgb']}")
        with Image.open(BytesIO(rgb_bytes)) as image:
            rgb = np.asarray(image.convert("RGB"))
        wh = tuple(row["original_wh"])
        if rgb.shape != (wh[1], wh[0], 3):
            raise ValueError("RGB size differs from the recorded original size")
        segments = superpixels(rgb)
        px = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, wh[0] - 1)
        py = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, wh[1] - 1)
        labels = segments[py, px]
        used = np.unique(labels)
        features = superpixel_features(segments, fmap, device, patch)[used]
        obs_point.append(ids.astype(np.int32))
        obs_region.append((total + np.searchsorted(used, labels)).astype(np.int32))
        region_view.append(np.full(len(used), v, np.int32))
        region_feat.append(features.astype(np.float16))
        total += len(used)
        xy = xyz[ids]
        bbox.append([*xy.min(0), *xy.max(0)])
        if (v + 1) % 25 == 0 or v + 1 == len(views):
            log(json.dumps(dict(stage="regions-view", room_id=meta["room_id"], view=v + 1, total=len(views),
                                elapsed=round(time.monotonic() - started, 1))))
    lengths = [len(x) for x in obs_point]
    arrays = dict(
        view_ptr=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        obs_point=np.concatenate(obs_point), obs_region=np.concatenate(obs_region),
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
    if r and (not np.isfinite(norms).all() or norms.max() > 1.01 or norms.min() <= 0):
        raise ValueError("Region features must be means of unit vectors")
    destination.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(destination / f"{name}.npy", array, allow_pickle=False)
    out = dict(schema_version=2, room_id=baseline.room_id, num_points=baseline.num_points,
               num_views=len(lengths), num_regions=r, num_observations=int(arrays["view_ptr"][-1]),
               policy=dict(POLICY, implementation_sha256=sha256(__file__)),
               base_metadata_sha256=sha256(base / "metadata.json"), seconds=time.monotonic() - started,
               artifact_sha256={f"{name}.npy": sha256(destination / f"{name}.npy") for name in arrays})
    write_json(destination / "metadata.json", out)
    write_json(destination / "verification.json", dict(
        status="PASS", room_id=baseline.room_id, metadata_sha256=sha256(destination / "metadata.json"),
        verification="region index range, per-view region ownership, finite mean-of-unit features, artifact hashes"))
    return out
