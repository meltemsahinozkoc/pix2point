"""Float64 CUDA projection with the unchanged CPU path as a boundary reference."""
import numpy as np
import torch

from .geometry import INVALID_DEPTH_METERS, project_visible as _cpu_project_visible


class CudaRoomProjector:
    """Keep one room on CUDA; accept already-corrected camera extrinsics.

    Correspondence decisions use float64. A conservative rounding-error bound
    detects uncertain pixel/front-plane/depth-threshold decisions; that entire
    view uses the CPU reference, preserving its original BLAS input shape.
    Returned arrays and counts follow geometry.project_visible exactly.
    """

    CHUNK_POINTS = 1_000_000
    _ROUNDING = 32 * np.finfo(np.float64).eps

    def __init__(self, xyz, device="cuda:0"):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CudaRoomProjector requires a CUDA device")
        source = np.asarray(xyz)
        if source.ndim != 2 or source.shape[1] != 3:
            raise ValueError("xyz must have shape (N, 3)")
        if len(source) > np.iinfo(np.int32).max:
            raise ValueError("point IDs exceed int32")
        # A private snapshot keeps fallback and device data identical if a caller
        # later changes its input array. Raw source mmap files remain untouched.
        self._xyz_host = np.array(source, dtype=np.float64, copy=True, order="C")
        self._xyz = torch.tensor(self._xyz_host, dtype=torch.float64, device=self.device)
        self._xyz_host.setflags(write=False)
        self._finite = torch.isfinite(self._xyz).all(dim=1)
        self.fallback_count = 0

    @torch.inference_mode()
    def project_visible(self, world_to_camera, intrinsics, depth_m, tolerance=0.2):
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        rt = np.asarray(world_to_camera, dtype=np.float64)
        k = np.asarray(intrinsics, dtype=np.float64)
        depth = np.asarray(depth_m, dtype=np.float64)
        if rt.shape not in ((3, 4), (4, 4)) or not np.isfinite(rt).all():
            raise ValueError("world_to_camera must be a finite 3x4 or 4x4 matrix")
        if rt.shape == (4, 4) and not np.allclose(rt[3], [0, 0, 0, 1]):
            raise ValueError("world_to_camera must be affine")
        if k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError("intrinsics must be finite 3x3 with last row [0, 0, 1]")
        if depth.ndim != 2 or min(depth.shape) == 0:
            raise ValueError("depth_m must be a nonempty 2D array")
        rotation = torch.tensor(rt[:3, :3], dtype=torch.float64, device=self.device)
        translation = torch.tensor(rt[:3, 3], dtype=torch.float64, device=self.device)
        calibration = torch.tensor(k, dtype=torch.float64, device=self.device)
        depth_gpu = torch.tensor(depth, dtype=torch.float64, device=self.device)
        parts = []
        with torch.autocast(device_type="cuda", enabled=False):
            for start in range(0, len(self._xyz), self.CHUNK_POINTS):
                stop = start + self.CHUNK_POINTS
                part = self._project_chunk(
                    start, self._xyz[start:stop], self._finite[start:stop],
                    rotation, translation, calibration, depth_gpu, tolerance)
                if part is None:
                    self.fallback_count += 1
                    return _cpu_project_visible(self._xyz_host, rt, k, depth, tolerance)
                parts.append(part)
        return {
            "point_ids": np.concatenate([p["point_ids"] for p in parts]) if parts else np.empty(0, np.int32),
            "uv": np.concatenate([p["uv"] for p in parts]) if parts else np.empty((0, 2), np.float32),
            "camera_z": np.concatenate([p["camera_z"] for p in parts]) if parts else np.empty(0, np.float32),
            "depth_error": np.concatenate([p["depth_error"] for p in parts]) if parts else np.empty(0, np.float32),
            "frustum_count": sum(p["frustum_count"] for p in parts),
            "valid_depth_count": sum(p["valid_depth_count"] for p in parts),
        }

    def _project_chunk(self, start, xyz, finite_xyz, rotation, translation, calibration, depth, tolerance):
        height, width = depth.shape
        camera = xyz @ rotation.T + translation
        projected = camera @ calibration.T
        camera_z, projected_z = camera[:, 2], projected[:, 2]
        uv = projected[:, :2] / projected_z[:, None]
        finite_uv = torch.isfinite(uv).all(dim=1)
        front = finite_xyz & torch.isfinite(camera_z) & (camera_z > 0) & finite_uv
        frustum = front & (uv[:, 0] >= 0) & (uv[:, 0] < width)
        frustum &= (uv[:, 1] >= 0) & (uv[:, 1] < height)

        # Bounds cover both double-precision dot-product implementations, the
        # translation, projection and division. No reduced-precision matmul.
        camera_error = self._ROUNDING * (xyz.abs() @ rotation.abs().T + translation.abs())
        projection_error = camera_error @ calibration.abs().T
        projection_error += self._ROUNDING * (camera.abs() @ calibration.abs().T)
        denominator = projected_z.abs() - projection_error[:, 2]
        uv_error = (projection_error[:, :2] + uv.abs() * projection_error[:, 2, None])
        uv_error = uv_error / denominator[:, None] + self._ROUNDING * uv.abs()
        possible_front = finite_xyz & (camera_z >= -camera_error[:, 2])
        uncertain = finite_xyz & (camera_z.abs() <= camera_error[:, 2])
        uncertain |= finite_xyz & (~torch.isfinite(camera).all(dim=1) | ~torch.isfinite(projected).all(dim=1))
        uncertain |= possible_front & ((denominator <= 0) | ~finite_uv | ~torch.isfinite(uv_error).all(dim=1))
        near_image = possible_front & (uv[:, 0] >= -uv_error[:, 0]) & (uv[:, 0] <= width + uv_error[:, 0])
        near_image &= (uv[:, 1] >= -uv_error[:, 1]) & (uv[:, 1] <= height + uv_error[:, 1])
        uncertain |= near_image & ((uv - uv.round()).abs() <= uv_error).any(dim=1)

        ids = torch.nonzero(frustum, as_tuple=False).flatten()
        pixel = torch.floor(uv[ids]).to(torch.int64)
        sampled_depth = depth[pixel[:, 1], pixel[:, 0]]
        usable = torch.isfinite(sampled_depth) & (sampled_depth > 0) & (sampled_depth < INVALID_DEPTH_METERS)
        difference = (projected_z[ids] - sampled_depth).abs()
        depth_error_bound = projection_error[ids, 2] + self._ROUNDING * (
            projected_z[ids].abs() + sampled_depth.abs() + abs(tolerance))
        threshold_uncertain = usable & ((difference - tolerance).abs() <= depth_error_bound)
        threshold_uncertain |= usable & (projected_z[ids].abs() <= projection_error[ids, 2])
        if bool(uncertain.any() | threshold_uncertain.any()):
            return None

        # Upstream visibility compares projected_z, while the saved diagnostic
        # uses camera_z. These differ for an accepted, near-canonical K last row.
        visible = usable & (projected_z[ids] >= 0) & (difference <= tolerance)
        selected = ids[visible]
        stored_uv = uv[selected].to(torch.float32).cpu().numpy()
        upper = np.nextafter(np.array([width, height], dtype=np.float32), np.float32(-np.inf))
        np.minimum(stored_uv, upper, out=stored_uv)
        return {
            "point_ids": (selected + start).to(torch.int32).cpu().numpy(),
            "uv": stored_uv,
            "camera_z": camera_z[selected].to(torch.float32).cpu().numpy(),
            "depth_error": (camera_z[selected] - sampled_depth[visible]).abs().to(torch.float32).cpu().numpy(),
            "frustum_count": len(ids),
            "valid_depth_count": int(usable.sum().item()),
        }
