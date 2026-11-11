"""Analytical cases exercising camera direction and visibility."""
import unittest
from unittest.mock import patch
import hashlib
import json
from pathlib import Path
from aligned_data import geometry
import warnings
import numpy as np
from aligned_data.geometry import INVALID_DEPTH_METERS, project_points, project_visible


class GeometryTests(unittest.TestCase):
    def test_world_to_camera_direction_and_stable_ids(self):
        rt = np.eye(4)
        rt[:3, 3] = [-10, -20, -30]
        k = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]])
        xyz = np.array([[10, 20, 29], [10.5, 20.5, 32], [10, 20, 32]])
        out = project_visible(xyz, rt, k, np.full((4, 4), 2.0))
        np.testing.assert_array_equal(out["point_ids"], [1, 2])
        np.testing.assert_allclose(out["uv"], [[1.5, 1.5], [1, 1]])
        np.testing.assert_allclose(out["camera_z"], 2)
        self.assertEqual(out["point_ids"].dtype, np.int32)
        self.assertEqual(out["uv"].dtype, np.float32)

    def test_occlusion_and_front_surface_mismatch(self):
        xyz = np.array([[0, 0, 1.0], [0, 0, 2.0], [0, 0, 3.0]])
        out = project_visible(xyz, np.eye(4), np.eye(3), [[2.0]], 0.2)
        np.testing.assert_array_equal(out["point_ids"], [1])
        self.assertEqual(out["frustum_count"], 3)
        self.assertEqual(out["valid_depth_count"], 3)

    def test_invalid_depth_values_excluded(self):
        depths = np.array([[0, INVALID_DEPTH_METERS, np.nan, np.inf, -1, 1]])
        xyz = np.array([[i, 0, 1] for i in range(6)])
        out = project_visible(xyz, np.eye(4), np.eye(3), depths)
        np.testing.assert_array_equal(out["point_ids"], [5])
        self.assertEqual(out["frustum_count"], 6)
        self.assertEqual(out["valid_depth_count"], 1)

    def test_bounds_and_floor_lookup(self):
        depth = np.array([[1.0, 2.0], [3.0, 4.0]])
        xyz = np.array([[3.8, 1.8, 2], [-0.01, 0, 1], [2, 0, 1],
                        [0, 2, 1], [0, -0.01, 1], [0, 0, 1]])
        out = project_visible(xyz, np.eye(4), np.eye(3), depth, 0)
        np.testing.assert_array_equal(out["point_ids"], [0, 5])
        np.testing.assert_allclose(out["uv"][0], [1.9, 0.9])

    def test_nonfinite_zero_and_extreme_points_are_safe(self):
        xyz = np.array([[0, 0, 0], [1, 1, -1], [np.nan, 0, 1],
                        [0, np.inf, 1], [1e308, 0, 1e-308], [0, 0, 1]])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = project_visible(xyz, np.eye(4), np.eye(3), [[1]])
        np.testing.assert_array_equal(out["point_ids"], [5])

    def test_empty_and_invalid_input(self):
        out = project_visible(np.empty((0, 3)), np.eye(4), np.eye(3), [[1]])
        self.assertEqual(out["uv"].shape, (0, 2))
        self.assertEqual(out["point_ids"].shape, (0,))
        with self.assertRaises(ValueError):
            project_visible([[0, 0, 1]], np.eye(4), np.eye(3), [[1]], -1)
        with self.assertRaises(ValueError):
            project_points([[0, 0]], np.eye(4), np.eye(3))

    def test_tolerance_inclusive_and_depth_error(self):
        xyz = np.array([[0, 0, 1.125], [0, 0, 1.25]])
        out = project_visible(xyz, np.eye(4), np.eye(3), [[1]], 0.125)
        np.testing.assert_array_equal(out["point_ids"], [0])
        np.testing.assert_allclose(out["depth_error"], [0.125])


    def test_float32_rounding_keeps_visible_uv_inside_upper_bounds(self):
        boundary = np.nextafter(4.0, 0.0)
        xyz = np.array([[boundary, 0, 1], [4, 0, 1], [0, boundary, 1], [0, 4, 1]])
        out = project_visible(xyz, np.eye(4), np.eye(3), np.ones((4, 4)))
        np.testing.assert_array_equal(out["point_ids"], [0, 2])
        self.assertTrue(np.all(out["uv"] < 4))
        expected = np.nextafter(np.float32(4), np.float32(-np.inf))
        np.testing.assert_array_equal(out["uv"], [[expected, 0], [0, expected]])
        np.testing.assert_array_equal(np.floor(out["uv"]), [[3, 0], [0, 3]])

    def test_calls_unchanged_upstream_projection(self):
        original = geometry._ditr_utils.points2image
        with patch.object(geometry._ditr_utils, "points2image", wraps=original) as upstream:
            result = project_visible([[0,0,1]], np.eye(4), np.eye(3), [[1]])
        upstream.assert_called_once()
        np.testing.assert_array_equal(result["point_ids"], [0])

    def test_pinned_vendor_bytes(self):
        root = Path(geometry.__file__).parent / "_vendor" / "ditr"
        manifest = json.loads((root / "SOURCES.json").read_text())
        self.assertEqual(manifest["revision"], "f66d1dadb82e97ded7750567a043e4783305b01c")
        for item in manifest["files"]:
            self.assertEqual(hashlib.sha256((root/item["path"]).read_bytes()).hexdigest(), item["sha256"])

if __name__ == "__main__":
    unittest.main()
