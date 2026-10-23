"""Measure whether S3DIS room points and 2D-3D-S frames share a coordinate frame, and in which camera convention.

For each candidate convention and a sample of same-room views this reports: fraction of points in front of
the camera and inside the image, agreement of projected z with the depth map, and agreement of the point's
own S3DIS colour with the image colour at its pixel versus a shuffled pairing of the same pixels. A real
registration shows consistent depth and image colour that matches far better than the shuffled pairing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from distillation import stanford2d3ds as s2d


def _colour_agreement(point_rgb: np.ndarray, image: np.ndarray, rows: np.ndarray, cols: np.ndarray, seed: int) -> dict:
    if not len(rows):
        return {"pairs": 0}
    pixel = image[rows, cols].astype(np.float64)
    point = point_rgb.astype(np.float64)
    shuffled = pixel[np.random.default_rng(seed).permutation(len(pixel))]
    matched = float(np.abs(point - pixel).mean())
    baseline = float(np.abs(point - shuffled).mean())
    return {"pairs": int(len(rows)), "mean_abs_rgb_diff": matched, "shuffled_mean_abs_rgb_diff": baseline,
            "ratio": matched / baseline if baseline else None}


def check_views(xyz: np.ndarray, rgb: np.ndarray, views: list[s2d.View], depth_tolerance: float,
                max_points: int = 200_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(xyz), size=min(max_points, len(xyz)), replace=False))
    xyz, rgb = np.asarray(xyz)[keep], np.asarray(rgb)[keep]
    room_min, room_max = xyz.min(0), xyz.max(0)
    report = {"sampled_points": int(len(xyz)), "views": [v.view_id for v in views], "conventions": {}}
    loaded = [(s2d.load_pose(v.pose), s2d.load_depth(v.depth), s2d.load_rgb(v.rgb)) for v in views]
    for convention in s2d.CAMERA_CONVENTIONS:
        per_view = []
        for view, (pose, depth, image) in zip(views, loaded):
            uv, z = s2d.project(xyz, pose["K"], pose["RT"], convention)
            vis = s2d.visibility(uv, z, depth, depth_tolerance)
            ok = vis["consistent"]
            residual = np.abs(vis["residual"][vis["has_depth"]])
            centre = s2d.camera_center(pose["RT"], convention)
            per_view.append({
                "view": view.view_id, "front": float(vis["front"].mean()), "inside": float(vis["inside"].mean()),
                "has_depth": int(vis["has_depth"].sum()), "consistent": int(ok.sum()),
                "consistent_of_has_depth": float(ok.sum() / max(1, vis["has_depth"].sum())),
                "median_abs_depth_residual_m": float(np.median(residual)) if len(residual) else None,
                "camera_centre": centre.tolist(),
                "centre_minus_camera_location_m": float(np.linalg.norm(centre - pose["camera_location"])),
                "centre_inside_room_bbox": bool(((centre >= room_min) & (centre <= room_max)).all()),
                "colour": _colour_agreement(rgb[ok], image, vis["rows"][ok], vis["cols"][ok], seed)})
        pairs = sum(v["colour"]["pairs"] for v in per_view)
        report["conventions"][convention] = {
            "per_view": per_view,
            "consistent_of_has_depth_mean": float(np.mean([v["consistent_of_has_depth"] for v in per_view])),
            "consistent_points_total": int(sum(v["consistent"] for v in per_view)),
            "colour_ratio_weighted": (sum(v["colour"]["ratio"] * v["colour"]["pairs"] for v in per_view if v["colour"]["pairs"])
                                      / pairs) if pairs else None,
            "centre_matches_camera_location": float(np.mean([v["centre_minus_camera_location_m"] < 1e-3 for v in per_view]))}
    ranked = sorted(report["conventions"], key=lambda c: -report["conventions"][c]["consistent_points_total"])
    report["most_consistent_convention"] = ranked[0]
    return report


def render_overlay(xyz: np.ndarray, rgb: np.ndarray, view: s2d.View, convention: str, depth_tolerance: float,
                   path: Path, max_points: int = 400_000, seed: int = 0) -> None:
    """Three panels: image | S3DIS point colours splatted at their projections | depth agreement (green/red)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(xyz), size=min(max_points, len(xyz)), replace=False)
    xyz, rgb = np.asarray(xyz)[keep], np.asarray(rgb)[keep]
    pose, depth, image = s2d.load_pose(view.pose), s2d.load_depth(view.depth), s2d.load_rgb(view.rgb)
    uv, z = s2d.project(xyz, pose["K"], pose["RT"], convention)
    vis = s2d.visibility(uv, z, depth, depth_tolerance)
    H, W = depth.shape
    colours = np.zeros_like(image)
    agreement = (image * 0.35).astype(np.uint8)
    order = np.argsort(-z)  # far first so nearer points overwrite
    for i in order[vis["inside"][order]]:
        r, c = vis["rows"][i], vis["cols"][i]
        sl = (slice(max(0, r - 1), min(H, r + 2)), slice(max(0, c - 1), min(W, c + 2)))
        if vis["consistent"][i]:
            colours[sl] = rgb[i]
            agreement[sl] = (40, 220, 40)
        elif vis["has_depth"][i]:
            agreement[sl] = (230, 40, 40)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([image, colours, agreement], axis=1)).save(path)
