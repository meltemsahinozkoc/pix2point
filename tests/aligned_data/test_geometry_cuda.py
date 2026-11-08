"""CPU-reference correspondence parity; CUDA cases use the caller-selected GPU."""
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from aligned_data import geometry
from aligned_data.geometry_cuda import CudaRoomProjector


class InputTests(unittest.TestCase):
    def test_cuda_device_required(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            CudaRoomProjector([[0, 0, 1]], "cpu")

    def test_invalid_shape_rejected_before_upload(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            CudaRoomProjector([[0, 0]], "cuda:0")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class CudaGeometryTests(unittest.TestCase):
    def compare(self, xyz, rt, k, depth, tolerance=.2, *, fallback=None):
        projector = CudaRoomProjector(xyz, "cuda:0")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            expected = geometry.project_visible(xyz, rt, k, depth, tolerance)
            actual = projector.project_visible(rt, k, depth, tolerance)
        self.assertEqual(set(expected), set(actual))
        for key in ("point_ids", "frustum_count", "valid_depth_count"):
            np.testing.assert_array_equal(actual[key], expected[key])
        for key in ("uv", "camera_z", "depth_error"):
            self.assertEqual(actual[key].dtype, np.float32)
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-7)
        self.assertEqual(actual["point_ids"].dtype, np.int32)
        if fallback is not None:
            self.assertEqual(projector.fallback_count, fallback)
        return actual

    def test_nonboundary_gpu_path_and_persistent_upload(self):
        xyz = np.array([[.4, .7, 2], [1.3, .6, 2], [2.2, 1.1, 2]], np.float32)
        projector = CudaRoomProjector(xyz, "cuda:0")
        before = xyz.copy()
        pointer = projector._xyz.data_ptr()
        for offset in (0, .125):
            rt = np.eye(4)
            rt[0, 3] = offset
            expected = geometry.project_visible(before, rt, np.eye(3), np.full((4, 4), 2.), .2)
            actual = projector.project_visible(rt, np.eye(3), np.full((4, 4), 2.), .2)
            np.testing.assert_array_equal(actual["point_ids"], expected["point_ids"])
            np.testing.assert_array_equal(actual["uv"], expected["uv"])
        xyz[:] = 0
        np.testing.assert_array_equal(projector._xyz.cpu().numpy(), before.astype(np.float64))
        self.assertEqual(projector._xyz.dtype, torch.float64)
        self.assertEqual(projector._xyz.data_ptr(), pointer)
        self.assertEqual(projector.fallback_count, 0)

    def test_world_to_camera_and_three_by_four_extrinsic(self):
        rt = np.eye(4)
        rt[:3, 3] = [-10, -20, -30]
        k = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]])
        self.compare([[10, 20, 29], [10.5, 20.5, 32], [10, 20, 32]],
                     rt[:3], k, np.full((4, 4), 2.))

    def test_invalid_depth_floor_bounds_and_inclusive_tolerance(self):
        depth = np.array([[0, geometry.INVALID_DEPTH_METERS, np.nan, np.inf, -1, 1.]])
        xyz = [[i + .25, .25, 1] for i in range(6)]
        out = self.compare(xyz, np.eye(4), np.eye(3), depth, fallback=0)
        np.testing.assert_array_equal(out["point_ids"], [5])
        self.compare([[3.8, 1.8, 2], [-.01, 0, 1], [2, 0, 1], [0, 2, 1], [0, 0, 1]],
                     np.eye(4), np.eye(3), [[1., 2.], [3., 4.]], 0, fallback=1)
        self.compare([[.25, .25, 1.125], [.25, .25, 1.25]], np.eye(4), np.eye(3),
                     [[1.]], .125, fallback=1)

    def test_front_surface_occlusion(self):
        out = self.compare([[.2, .3, 1.], [.3, .4, 2.], [.4, .5, 3.]],
                           np.eye(4), np.eye(3), [[2.]], fallback=0)
        np.testing.assert_array_equal(out["point_ids"], [1])

    def test_nonfinite_extreme_empty_points(self):
        self.compare([[0, 0, 0], [1, 1, -1], [np.nan, 0, 1], [0, np.inf, 1],
                      [1e308, 0, 1e-308], [.2, .3, 1]], np.eye(4), np.eye(3), [[1.]])
        out = self.compare(np.empty((0, 3)), np.eye(4), np.eye(3), [[1.]], fallback=0)
        self.assertEqual(out["uv"].shape, (0, 2))

    def test_pixel_and_float32_upper_boundary(self):
        edge = np.nextafter(4., 0.)
        out = self.compare([[edge, 0, 1], [4, 0, 1], [0, edge, 1], [0, 4, 1]],
                           np.eye(4), np.eye(3), np.ones((4, 4)), fallback=1)
        np.testing.assert_array_equal(out["point_ids"], [0, 2])
        self.assertTrue(np.all(out["uv"] < 4))

    def test_projected_z_visibility_and_camera_z_diagnostic(self):
        k = np.eye(3)
        k[2, 2] += 5e-6  # Accepted by the CPU allclose validation.
        xyz = [[.23, .37, 1.1]]
        out = self.compare(xyz, np.eye(4), k, [[1.]], .100001, fallback=0)
        self.assertEqual(len(out["point_ids"]), 0)  # camera_z alone would accept.
        out = self.compare(xyz, np.eye(4), k, [[1.]], .10001, fallback=0)
        np.testing.assert_allclose(out["depth_error"], [.1], atol=1e-7)

    def test_area5b_correction_applied_only_by_caller(self):
        rt = geometry.registered_extrinsic(np.eye(4)[:3], "area_5b")
        self.compare([[.4, .7, 2], [1.3, .6, 2]], rt, np.eye(3), np.full((8, 8), 2.))

    def test_randomized_chunked_parity(self):
        rng = np.random.default_rng(55)
        xyz = rng.uniform([-.5, -.5, .5], [3, 3, 3], size=(2017, 3))
        rt = np.eye(4)
        theta = .23
        rt[:3, :3] = [[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                      [-np.sin(theta), 0, np.cos(theta)]]
        rt[:3, 3] = [.17, -.24, .11]
        k = np.array([[2.3, .02, .61], [0, 2.7, .43], [0, 0, 1]])
        with patch.object(CudaRoomProjector, "CHUNK_POINTS", 127):
            self.compare(xyz, rt, k, rng.uniform(.4, 3., (8, 9)), .2, fallback=0)

    def test_validation_matches_cpu(self):
        projector = CudaRoomProjector([[.2, .3, 1]], "cuda:0")
        for rt, k, depth, tolerance in [
            (np.eye(4), np.eye(3), [[1]], -1),
            (np.eye(4), np.eye(3), [[1]], np.nan),
            (np.eye(4), np.eye(3), [], .2),
            (np.ones((4, 4)), np.eye(3), [[1]], .2),
            (np.eye(4), np.ones((3, 3)), [[1]], .2),
            (np.eye(4), np.eye(2), [[1]], .2),
        ]:
            with self.subTest(tolerance=tolerance, shape=np.shape(depth)), self.assertRaises(ValueError):
                projector.project_visible(rt, k, depth, tolerance)


if __name__ == "__main__":
    unittest.main()
