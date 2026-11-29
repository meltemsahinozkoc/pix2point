
"""P2 teacher-target policies.

The baseline policy stays in targets.build_room_targets and is not routed here.
It is direct patch assignment, every geometrically valid view, uniform mean
aggregation, and no reliability weight.

Coordinates use the same scale as pixel_to_patch:

    col = u * image_size / W / patch_size
    row = v * image_size / H / patch_size

Direct assignment is floor of those coordinates, clipped to the grid.

Bilinear assignment interpolates between patch centers. The center of patch i is
continuous coordinate i + 0.5. Let x = clip(col, 0, just-below-grid) - 0.5 and
clip x to [0, grid - 1], and the same for y. Standard bilinear weights mix the
four neighboring patch features. The outer half of the first and last patches
falls on that edge patch, so a pixel on a patch center receives that patch alone.
Each patch feature is L2-normalised before weighting.

View selection uses the direct unit feature of each geometrically valid view.

all keeps every valid view.
random keeps min(max_views, n) views. The numpy Generator seed is selection_seed.
Points are visited in ascending id and the chosen positions are sorted.
consistency keeps views whose cosine with the normalised mean of the valid direct
features is at least consistency_min_cosine. If that mean has norm <= 1e-6, every
score is 0. If none pass, the highest score is kept and ties use the lowest view
index. max_views, when set, then keeps that many highest scores.

Reliability:

r_view = clip(1 - abs(z_cam - depth) / depth_tolerance, 0, 1). It is 0 on the
acceptance boundary, so that observation is dropped.
r_patch for direct assignment is clip(1 - distance(coord, patch center) / sqrt(0.5), 0, 1).
A cell corner has weight 0 and is dropped. For bilinear assignment the bilinear
weights are the patch weights.
none uses weight 1 and requires aggregation mean.
patch uses the patch weight and requires aggregation weighted.
joint multiplies the patch weight by r_view and requires aggregation weighted.

mean averages the per-view unit features. A bilinear view is collapsed with its
bilinear weights, normalised, then averaged across views. weighted is the
normalised weighted mean of the patch contributions. A point with no positive
weight, or whose mean has norm <= 1e-6, is invalid. n_views counts kept views
that contributed positive weight.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from distillation.stanford2d3ds import project, visibility
from types import SimpleNamespace

# Utilities copied from the same legacy teacher definition; main lacks this API.
def Preprocess(image_size=518, patch_size=14):
    return SimpleNamespace(image_size=image_size, patch_size=patch_size, grid=image_size//patch_size)

def patch_coordinates(uv, image_hw, pre):
    height, width = image_hw
    col = np.asarray(uv[:, 0], np.float64) * pre.image_size / width / pre.patch_size
    row = np.asarray(uv[:, 1], np.float64) * pre.image_size / height / pre.patch_size
    return np.stack([row, col], 1)

EPS = 1e-6
CENTER_RADIUS = math.sqrt(0.5)
PATCH_ASSIGNMENTS = ("direct", "bilinear")
VIEW_SELECTIONS = ("all", "random", "consistency")
RELIABILITIES = ("none", "patch", "joint")
AGGREGATIONS = ("mean", "weighted")


def is_baseline_policy(policy: dict | None) -> bool:
    if not policy:
        return True
    return (policy.get("patch_assignment", "direct") == "direct"
            and policy.get("view_selection", "all") == "all"
            and policy.get("reliability", "none") == "none"
            and policy.get("aggregation", "mean") == "mean")


def validate_policy(policy: dict) -> None:
    if policy.get("candidate_views", "same_room") != "same_room":
        raise ValueError("candidate_views must be same_room; P2 selects inside that pool")
    if policy["patch_assignment"] not in PATCH_ASSIGNMENTS:
        raise ValueError(f"patch_assignment must be one of {PATCH_ASSIGNMENTS}")
    if policy["view_selection"] not in VIEW_SELECTIONS:
        raise ValueError(f"view_selection must be one of {VIEW_SELECTIONS}")
    if policy["reliability"] not in RELIABILITIES:
        raise ValueError(f"reliability must be one of {RELIABILITIES}")
    if policy["aggregation"] not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
    weighted = policy["reliability"] != "none"
    if weighted and policy["aggregation"] != "weighted":
        raise ValueError("reliability requires aggregation=weighted")
    if not weighted and policy["aggregation"] != "mean":
        raise ValueError("aggregation=weighted requires reliability patch or joint")
    max_views = policy["max_views"]
    if policy["view_selection"] == "random":
        if not isinstance(max_views, int) or isinstance(max_views, bool) or max_views < 1:
            raise ValueError("random view selection requires max_views >= 1")
    elif policy["view_selection"] == "all":
        if max_views is not None:
            raise ValueError("view_selection=all does not take max_views")
    elif max_views is not None and (not isinstance(max_views, int) or isinstance(max_views, bool) or max_views < 1):
        raise ValueError("max_views must be null or a positive integer")
    tau = policy["consistency_min_cosine"]
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not 0 < float(tau) <= 1:
        raise ValueError("consistency_min_cosine must be in (0, 1]")
    if not isinstance(policy["selection_seed"], int) or isinstance(policy["selection_seed"], bool) or policy["selection_seed"] < 0:
        raise ValueError("selection_seed must be a nonnegative integer")


def bilinear_support(row, col, grid: int):
    """Patch-center bilinear weights. Returns r0, c0, r1, c1 and four weights."""
    row = np.clip(np.asarray(row, np.float64), 0, np.nextafter(float(grid), 0.0))
    col = np.clip(np.asarray(col, np.float64), 0, np.nextafter(float(grid), 0.0))
    zeros = np.zeros(len(row), np.float64)
    if grid <= 1:
        z = np.zeros(len(row), np.int64)
        return z, z, z, z, np.ones(len(row)), zeros, zeros, zeros
    y = np.clip(row - 0.5, 0, grid - 1)
    x = np.clip(col - 0.5, 0, grid - 1)
    r0 = np.floor(y).astype(np.int64)
    c0 = np.floor(x).astype(np.int64)
    dr = np.where(r0 >= grid - 1, 0.0, y - r0)
    dc = np.where(c0 >= grid - 1, 0.0, x - c0)
    r0 = np.clip(r0, 0, grid - 1)
    c0 = np.clip(c0, 0, grid - 1)
    r1 = np.minimum(r0 + 1, grid - 1)
    c1 = np.minimum(c0 + 1, grid - 1)
    return r0, c0, r1, c1, (1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc


def patch_reliability(row, col, grid: int) -> np.ndarray:
    assigned_r = np.clip(np.floor(row), 0, grid - 1)
    assigned_c = np.clip(np.floor(col), 0, grid - 1)
    dist = np.hypot(np.asarray(row, np.float64) - (assigned_r + 0.5),
                    np.asarray(col, np.float64) - (assigned_c + 0.5))
    return np.clip(1.0 - dist / CENTER_RADIUS, 0, 1)


def view_reliability(residual, tolerance: float) -> np.ndarray:
    return np.clip(1.0 - np.abs(np.asarray(residual, np.float64)) / float(tolerance), 0, 1)


def selection_mask(point, view, cosine, policy: dict) -> np.ndarray:
    point = np.asarray(point)
    view = np.asarray(view)
    if policy["view_selection"] == "all" or len(point) == 0:
        return np.ones(len(point), dtype=bool)
    order = np.argsort(point, kind="mergesort")
    _, starts, counts = np.unique(point[order], return_index=True, return_counts=True)
    keep = np.zeros(len(point), dtype=bool)
    rng = np.random.default_rng(int(policy["selection_seed"]))
    max_views = policy["max_views"]
    tau = float(policy["consistency_min_cosine"])
    for start, count in zip(starts, counts):
        idx = order[int(start):int(start) + int(count)]
        if policy["view_selection"] == "random":
            take = min(int(max_views), int(count))
            chosen = idx if take == int(count) else idx[np.sort(rng.choice(int(count), size=take, replace=False))]
            keep[chosen] = True
            continue
        scores = np.asarray(cosine)[idx]
        passed = idx[scores >= tau]
        if len(passed) == 0:
            best = scores.max()
            cand = idx[scores == best]
            passed = np.asarray([cand[np.argmin(view[cand])]])
        if max_views is not None and len(passed) > int(max_views):
            rank = np.lexsort((view[passed], -np.asarray(cosine)[passed]))
            passed = passed[rank[:int(max_views)]]
        keep[passed] = True
    return keep


def _units(feature_map: np.ndarray, device: torch.device):
    fmap = torch.from_numpy(np.asarray(feature_map, dtype=np.float32)).to(device)
    channels, _, width = fmap.shape
    units = F.normalize(fmap, dim=0, eps=EPS).reshape(channels, -1).T.contiguous()
    return units, int(width)


def _direct_flat(row, col, grid: int, width: int, device: torch.device):
    patch = np.clip(np.floor(np.stack([np.asarray(row), np.asarray(col)], 1)), 0, grid - 1).astype(np.int64)
    flat = torch.from_numpy(patch[:, 0] * width + patch[:, 1]).to(device)
    return patch, flat


def build_room_targets_p2(xyz, cameras: Iterable, features: np.ndarray, pre: Preprocess,
                           convention: str, depth_tolerance: float, device: str,
                           keep_observations: bool, policy: dict) -> dict:
    from distillation.targets import target_stats

    policy = {**policy, "candidate_views": policy.get("candidate_views", "same_room")}
    validate_policy(policy)
    number_points = len(xyz)
    number_views = len(features)
    channels = int(features.shape[1])
    dev = torch.device(device)
    grid = pre.grid
    records = []
    per_view = []
    seen = 0
    consistency = policy["view_selection"] == "consistency"
    total = torch.zeros(number_points, channels, device=dev) if consistency else None
    count = torch.zeros(number_points, device=dev) if consistency else None
    for view_index, (intrinsics, pose, depth) in enumerate(cameras):
        if view_index >= number_views:
            raise ValueError("more cameras than feature maps")
        seen += 1
        pixels, camera_z = project(xyz, intrinsics, pose, convention)
        visible = visibility(pixels, camera_z, depth, depth_tolerance)
        valid_index = np.flatnonzero(visible["consistent"])
        per_view.append({"view": view_index, "front": int(visible["front"].sum()),
                         "inside": int(visible["inside"].sum()),
                         "has_depth": int(visible["has_depth"].sum()), "valid": int(len(valid_index))})
        if not len(valid_index):
            continue
        coord = patch_coordinates(pixels[valid_index], depth.shape, pre)
        record = {"view": view_index, "point": valid_index.astype(np.int64),
                  "row": np.asarray(coord[:, 0], np.float64), "col": np.asarray(coord[:, 1], np.float64),
                  "residual": np.asarray(visible["residual"][valid_index], np.float64),
                  "uv": np.asarray(pixels[valid_index], np.float32)}
        records.append(record)
        if consistency:
            units, width = _units(features[view_index], dev)
            _, flat = _direct_flat(record["row"], record["col"], grid, width, dev)
            points = torch.from_numpy(record["point"]).to(dev)
            total.index_add_(0, points, units[flat])
            count.index_add_(0, points, torch.ones(len(valid_index), device=dev))
    if seen != number_views:
        raise ValueError(f"{number_views} feature maps but {seen} cameras")

    cosine = None
    if consistency and records:
        mean = total / count.clamp(min=1)[:, None]
        norm = mean.norm(dim=1)
        mean = mean / torch.where(norm > EPS, norm, torch.ones_like(norm))[:, None]
        parts = []
        for record in records:
            units, width = _units(features[record["view"]], dev)
            _, flat = _direct_flat(record["row"], record["col"], grid, width, dev)
            points = torch.from_numpy(record["point"]).to(dev)
            score = (units[flat] * mean[points]).sum(1)
            defined = norm[points] > EPS
            parts.append(torch.where(defined, score, torch.zeros_like(score)).detach().cpu().numpy())
        cosine = np.concatenate(parts)
    if records:
        point = np.concatenate([item["point"] for item in records])
        view_ids = np.concatenate([np.full(len(item["point"]), item["view"], np.int32) for item in records])
    else:
        point = np.zeros(0, np.int64)
        view_ids = np.zeros(0, np.int32)
    mask = selection_mask(point, view_ids, cosine, policy)
    offset = 0
    for record in records:
        record["keep"] = mask[offset:offset + len(record["point"])]
        offset += len(record["point"])

    accumulated = torch.zeros(number_points, channels, device=dev)
    weight_sum = torch.zeros(number_points, device=dev)
    view_count = torch.zeros(number_points, dtype=torch.int32, device=dev)
    observations = {name: [] for name in ("obs_point", "obs_view", "obs_uv", "obs_patch")}
    for record in records:
        selected = np.asarray(record["keep"], dtype=bool)
        if not np.any(selected):
            continue
        row = record["row"][selected]
        col = record["col"][selected]
        chosen = record["point"][selected]
        units, width = _units(features[record["view"]], dev)
        if policy["reliability"] == "joint":
            view_factor = view_reliability(record["residual"][selected], depth_tolerance)
        else:
            view_factor = np.ones(len(row), np.float64)
        positive = np.zeros(len(row), dtype=bool)
        if policy["patch_assignment"] == "direct":
            patch, flat_all = _direct_flat(row, col, grid, width, dev)
            if policy["reliability"] == "none":
                patch_weight = np.ones(len(row), np.float64)
            else:
                patch_weight = patch_reliability(row, col, grid)
            weights = patch_weight * view_factor
            positive = weights > 0
            if np.any(positive):
                flat = flat_all[torch.from_numpy(positive).to(dev)]
                pts = torch.from_numpy(chosen[positive]).to(dev)
                values = units[flat]
                if policy["aggregation"] == "mean":
                    ww = torch.ones(int(positive.sum()), device=dev)
                else:
                    ww = torch.from_numpy(weights[positive].astype(np.float32)).to(dev)
                accumulated.index_add_(0, pts, values * ww[:, None])
                weight_sum.index_add_(0, pts, ww)
        else:
            support = bilinear_support(row, col, grid)
            neighbors = ((support[0], support[1], support[4]), (support[0], support[3], support[5]),
                         (support[2], support[1], support[6]), (support[2], support[3], support[7]))
            blended = torch.zeros(len(row), channels, device=dev)
            blend_weight = torch.zeros(len(row), device=dev)
            for rr, cc, raw_weight in neighbors:
                weights = np.asarray(raw_weight, np.float64) * view_factor
                active = weights > 0
                if not np.any(active):
                    continue
                positive |= active
                flat = torch.from_numpy(rr[active].astype(np.int64) * width + cc[active].astype(np.int64)).to(dev)
                ww = torch.from_numpy(weights[active].astype(np.float32)).to(dev)
                taken = units[flat] * ww[:, None]
                local = torch.zeros(len(row), dtype=torch.bool, device=dev)
                local[torch.from_numpy(np.flatnonzero(active)).to(dev)] = True
                blended[local] += taken
                blend_weight[local] += ww
            if policy["aggregation"] == "mean":
                usable = (blend_weight > 0).detach().cpu().numpy()
                if np.any(usable):
                    view_units = F.normalize(blended[torch.from_numpy(usable).to(dev)], dim=1, eps=EPS)
                    pts = torch.from_numpy(chosen[usable]).to(dev)
                    accumulated.index_add_(0, pts, view_units)
                    weight_sum.index_add_(0, pts, torch.ones(int(usable.sum()), device=dev))
                positive = usable
            elif np.any(positive) or float(blend_weight.sum()) > 0:
                pts = torch.from_numpy(chosen).to(dev)
                accumulated.index_add_(0, pts, blended)
                weight_sum.index_add_(0, pts, blend_weight)
        if np.any(positive):
            hit = torch.from_numpy(chosen[positive]).to(dev)
            view_count.index_add_(0, hit, torch.ones(len(hit), dtype=torch.int32, device=dev))
            if keep_observations:
                patch, _ = _direct_flat(row, col, grid, width, dev)
                observations["obs_point"].append(chosen[positive].astype(np.int64))
                observations["obs_view"].append(np.full(int(np.count_nonzero(positive)), record["view"], np.int32))
                observations["obs_uv"].append(record["uv"][selected][positive].astype(np.float32))
                observations["obs_patch"].append(np.asarray(patch)[positive].astype(np.int16))
    has_weight = weight_sum > 0
    safe = torch.where(has_weight, weight_sum, torch.ones_like(weight_sum))
    accumulated = torch.where(has_weight[:, None], accumulated / safe[:, None], torch.zeros_like(accumulated))
    norm = accumulated.norm(dim=1)
    valid = has_weight & (norm > EPS)
    safe_norm = torch.where(valid, norm, torch.ones_like(norm))
    accumulated = accumulated / safe_norm[:, None]
    accumulated = accumulated.clone()
    accumulated[~valid] = 0
    n_views = view_count.detach().cpu().numpy().astype(np.int16)
    valid_np = valid.detach().cpu().numpy()
    result = {"target": accumulated.detach().half().cpu().numpy(), "valid": valid_np,
              "n_views": n_views, "per_view": per_view,
              "degenerate_mean_points": int((has_weight.detach().cpu().numpy() & ~valid_np).sum())}
    if keep_observations:
        empty = {"obs_point": (np.int64, (0,)), "obs_view": (np.int32, (0,)),
                 "obs_uv": (np.float32, (0, 2)), "obs_patch": (np.int16, (0, 2))}
        for name, (dtype, shape) in empty.items():
            parts = observations[name]
            result[name] = np.concatenate(parts) if parts else np.zeros(shape, dtype)
    result["stats"] = target_stats(result["valid"], n_views)
    return result

