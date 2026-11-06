"""Raw S3DIS projection through DITR's unchanged points2image function."""
import numpy as np
from ._vendor.ditr.pointcept.datasets import utils as _ditr_utils

INVALID_DEPTH_METERS = 65535.0 / 512.0

# Exact DITR f66d1da prepare_raw_data.py constant. Raw points are not room-aligned.
AREA_5B_CORRECTION = np.array([[0, -1, 0, 6.22617759],
                              [1, 0, 0, 4.09703582],
                              [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def registered_extrinsic(world_to_camera, registered_area):
    """Apply DITR's right-multiplied Area 5b transform exactly once."""
    rt = np.asarray(world_to_camera, dtype=np.float64)
    if registered_area != "area_5b":
        return rt
    if rt.shape not in ((3, 4), (4, 4)) or not np.isfinite(rt).all():
        raise ValueError("world_to_camera must be a finite 3x4 or 4x4 matrix")
    if rt.shape == (4, 4) and not np.allclose(rt[3], [0, 0, 0, 1]):
        raise ValueError("world_to_camera must be affine")
    return rt @ AREA_5B_CORRECTION


def project_points(xyz, world_to_camera, intrinsics):
    """Return pixel uv, camera_z, and finite in_front mask in original row order."""
    xyz = np.asarray(xyz, dtype=np.float64)
    rt = np.asarray(world_to_camera, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    if rt.shape not in ((3, 4), (4, 4)) or not np.isfinite(rt).all():
        raise ValueError("world_to_camera must be a finite 3x4 or 4x4 matrix")
    if rt.shape == (4, 4) and not np.allclose(rt[3], [0, 0, 0, 1]):
        raise ValueError("world_to_camera must be affine")
    if k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("intrinsics must be finite 3x3 with last row [0, 0, 1]")
    uv = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    camera_z = np.full(len(xyz), np.nan, dtype=np.float64)
    finite_ids = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        camera = xyz[finite_ids] @ rt[:3, :3].T + rt[:3, 3]
        projected = camera @ k.T
        camera_z[finite_ids] = camera[:, 2]
        uv[finite_ids] = projected[:, :2] / projected[:, 2, None]
    in_front = (camera_z > 0) & np.isfinite(camera_z) & np.isfinite(uv).all(axis=1)
    return {"uv": uv, "camera_z": camera_z, "in_front": in_front}


def project_visible(xyz, world_to_camera, intrinsics, depth_m, tolerance=0.2):
    """Return visible original row IDs and floating pixel coordinates.

    Use raw metric XYZ and camera_rt_matrix directly. depth_m is camera Z in
    meters: Stanford2D3DS PNG values divided by 512. Invalid depth codes 0 and
    65535 are excluded before calling upstream projection. Lookup uses floor;
    depth_error is absolute camera-Z minus image-depth error in meters.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2 or min(depth.shape) == 0:
        raise ValueError("depth_m must be a nonempty 2D array")
    xyz = np.asarray(xyz, dtype=np.float64)
    rt = np.asarray(world_to_camera, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    projected = project_points(xyz, rt, k)
    z = projected["camera_z"]
    if len(z) > np.iinfo(np.int32).max:
        raise ValueError("point IDs exceed int32")
    usable_depth = np.isfinite(depth) & (depth > 0) & (depth < INVALID_DEPTH_METERS)
    filtered_depth = np.where(usable_depth, depth, np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        uv, visible = _ditr_utils.points2image(
            xyz, rt, k, depth.shape, depth=filtered_depth, error_margin=tolerance
        )
    h, w = depth.shape
    frustum = projected["in_front"] & (uv[:, 0] >= 0) & (uv[:, 0] < w)
    frustum &= (uv[:, 1] >= 0) & (uv[:, 1] < h)
    frustum_ids = np.flatnonzero(frustum)
    pixel = np.floor(uv[frustum_ids]).astype(np.int64)
    valid_depth = usable_depth[pixel[:, 1], pixel[:, 0]]
    valid_ids = frustum_ids[valid_depth]
    allowed = np.zeros(len(z), dtype=bool)
    allowed[valid_ids] = True
    ids = np.flatnonzero(visible & allowed)
    pixel = np.floor(uv[ids]).astype(np.int64)
    errors = np.abs(z[ids] - depth[pixel[:, 1], pixel[:, 0]])
    stored_uv = uv[ids].astype(np.float32)
    # A valid double coordinate just below W/H may round to W/H in float32.
    # Only already-visible points reach this clamp; outside points stay excluded.
    upper = np.nextafter(np.array([w, h], dtype=np.float32), np.float32(-np.inf))
    np.minimum(stored_uv, upper, out=stored_uv)
    return {
        "point_ids": ids.astype(np.int32),
        "uv": stored_uv,
        "camera_z": z[ids].astype(np.float32),
        "depth_error": errors.astype(np.float32),
        "frustum_count": int(len(frustum_ids)),
        "valid_depth_count": int(len(valid_ids)),
    }
