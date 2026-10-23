"""Verify cached teacher targets on real data (CPU): normalisation, masks, index alignment, reprojection, PCA view.

For every room of a teacher config: valid targets are finite and unit norm and invalid rows are zero.
For a random sample of valid points, the target is recomputed from the stored point-view observations
and the cached feature maps. For a sample of observations, the stored pixel is reprojected from the point's
XYZ and that view's pose. Optionally renders target PCA colours for one room.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import write_json
from baseline.data import CachedRooms
from distillation import stanford2d3ds as s2d
from distillation.config import read_teacher_config
from distillation.pipeline import manifest_rooms, room_views
from distillation.targets import TargetStore
from distillation.teacher import load_room_features


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--render-room", help="room id for a PCA-colour top view")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("--out exists; choose a fresh directory")
    config = read_teacher_config(args.config)
    _, rooms = manifest_rooms(config)
    views, _ = room_views(config, rooms)
    store = TargetStore(Path(config["target_root"]), Path(config["cache_root"]))
    cache = CachedRooms(Path(config["cache_root"]))
    rng = np.random.default_rng(0)
    report, pca_pool = {"rooms": {}}, []
    for room_id in rooms:
        if not store.has(room_id):
            report["rooms"][room_id] = {"targets": "none (no registered views)"}
            continue
        t = store.get(room_id)
        target, valid, n_views = np.asarray(t["target"], np.float32), np.asarray(t["valid"]), np.asarray(t["n_views"])
        if not valid.any():
            report["rooms"][room_id] = {"targets": "none valid (0 points with a consistent view)"}
            continue
        norms = np.linalg.norm(target, axis=1)
        d = Path(config["target_root"]) / "rooms" / room_id
        if not (d / "obs_point.npy").is_file():
            ap.error(f"{room_id}: no observation files; rebuild targets without --no-observations to run this check")
        obs = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in ("obs_point", "obs_view", "obs_uv", "obs_patch")}
        feats, fmeta = load_room_features(Path(config["feature_root"]), room_id, verify=False)
        order = np.argsort(obs["obs_point"], kind="stable")
        sorted_points = np.asarray(obs["obs_point"])[order]
        picks = rng.choice(np.flatnonzero(valid), size=min(args.samples, int(valid.sum())), replace=False)
        cos = []
        for p in picks:
            lo, hi = np.searchsorted(sorted_points, [p, p + 1])
            rows = order[lo:hi]
            z = np.stack([feats[obs["obs_view"][j]][:, obs["obs_patch"][j, 0], obs["obs_patch"][j, 1]].astype(np.float32)
                          for j in rows])
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            m = z.mean(0)
            cos.append(float(m @ target[p] / np.linalg.norm(m) / max(np.linalg.norm(target[p]), 1e-12)))
        room = cache.get(room_id)
        by_id = {v.view_id: v for v in views[room_id]}
        reproj = []
        for j in rng.choice(len(obs["obs_point"]), size=min(200, len(obs["obs_point"])), replace=False):
            view = by_id[fmeta["view_ids"][obs["obs_view"][j]]]
            pose = s2d.load_pose(view.pose)
            uv, _ = s2d.project(np.asarray(room.xyz[[obs["obs_point"][j]]]), pose["K"], pose["RT"], config["camera_convention"])
            reproj.append(float(np.abs(uv[0] - obs["obs_uv"][j]).max()))
        report["rooms"][room_id] = {
            "points": int(len(valid)), "coverage": float(valid.mean()),
            "all_finite": bool(np.isfinite(target).all()),
            "valid_norm_min": float(norms[valid].min()), "valid_norm_max": float(norms[valid].max()),
            "invalid_rows_zero": bool((target[~valid] == 0).all()),
            "degenerate_mean_points": int(t["metadata"]["degenerate_mean_points"]),
            "n_views_mean_valid": float(n_views[valid].mean()), "single_view_fraction_of_valid": float((n_views[valid] == 1).mean()),
            "recomputed_target_cosine_min": float(min(cos)), "recomputed_target_cosine_mean": float(np.mean(cos)),
            "reprojection_max_abs_px": float(max(reproj)), "observations": int(len(obs["obs_point"]))}
        pca_pool.append(target[rng.choice(np.flatnonzero(valid), size=min(5000, int(valid.sum())), replace=False)])
        r = report["rooms"][room_id]
        print(f"{room_id}: cov {r['coverage']:.3f} norm [{r['valid_norm_min']:.4f},{r['valid_norm_max']:.4f}] "
              f"recompute cos min {r['recomputed_target_cosine_min']:.5f} reproj {r['reprojection_max_abs_px']:.2e}px", flush=True)
    checked = [r for r in report["rooms"].values() if "coverage" in r]
    total = sum(r["points"] for r in checked)
    report["overall"] = {
        "rooms_with_targets": len(checked), "rooms_without_targets": [k for k, r in report["rooms"].items() if "coverage" not in r],
        "points": total, "coverage": sum(r["coverage"] * r["points"] for r in checked) / total,
        "all_finite": all(r["all_finite"] for r in checked), "invalid_rows_zero": all(r["invalid_rows_zero"] for r in checked),
        "valid_norm_range": [min(r["valid_norm_min"] for r in checked), max(r["valid_norm_max"] for r in checked)],
        "recomputed_target_cosine_min": min(r["recomputed_target_cosine_min"] for r in checked),
        "reprojection_max_abs_px": max(r["reprojection_max_abs_px"] for r in checked)}
    args.out.mkdir(parents=True)
    write_json(args.out / "targets_check.json", report)
    print(json.dumps(report["overall"], indent=1))
    if args.render_room:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pool = np.concatenate(pca_pool)
        mean = pool.mean(0)
        basis = np.linalg.svd(pool - mean, full_matrices=False)[2][:3]
        t = store.get(args.render_room)
        room = cache.get(args.render_room)
        xyz, valid = np.asarray(room.xyz), np.asarray(t["valid"])
        proj = (np.asarray(t["target"], np.float32) - mean) @ basis.T
        lo, hi = np.percentile(proj[valid], [2, 98], axis=0)
        colour = np.clip((proj - lo) / (hi - lo), 0, 1)
        colour[~valid] = 0.55
        z0, z1 = xyz[:, 2].min(), xyz[:, 2].max()
        keep = np.flatnonzero(xyz[:, 2] < z0 + 0.6 * (z1 - z0))
        keep = keep[rng.permutation(len(keep))[:300_000]]
        keep = keep[np.argsort(xyz[keep, 2])]
        fig, ax = plt.subplots(1, 2, figsize=(14, 7))
        ax[0].scatter(xyz[keep, 0], xyz[keep, 1], c=np.asarray(room.rgb)[keep] / 255., s=1.5, marker=".", linewidths=0)
        ax[0].set_title("S3DIS point colours", fontsize=22)
        ax[1].scatter(xyz[keep, 0], xyz[keep, 1], c=colour[keep], s=1.5, marker=".", linewidths=0)
        ax[1].set_title("teacher target PCA (grey = no valid view)", fontsize=22)
        for a in ax:
            a.set_aspect("equal")
            a.axis("off")
        fig.suptitle(f"{args.render_room}: DINOv2-S targets on points (top view, below 60% height)", fontsize=20)
        fig.tight_layout()
        fig.savefig(args.out / f"targets_pca_{args.render_room.replace('/', '_')}.png", dpi=110)


if __name__ == "__main__":
    main()
