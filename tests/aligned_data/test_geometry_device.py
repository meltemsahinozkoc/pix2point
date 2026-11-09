"""Device selection and output guards tested without allocating CUDA tensors."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aligned_data.__main__ import main
from aligned_data.config import validate_config, validate_geometry_device
from aligned_data.full import cache_all
from aligned_data.pipeline import _save_cuda_geometry, _signature


class GeometryDeviceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="aligned-device-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = dict(room_id="Area_3/office_10", device="cpu", **{
            key: str(self.root / key) for key in
            ("room_cache", "registered_root", "output_root", "torch_hub")})

    def test_default_config_and_signatures_stay_compatible(self):
        original = validate_config(self.config)
        self.assertNotIn("geometry_device", original)
        for device in ("cpu", "cuda", "cuda:0", "cuda:12"):
            with self.subTest(device=device):
                config = validate_config(dict(self.config, geometry_device=device))
                self.assertEqual(config["geometry_device"], device)
                for features in (False, True):
                    self.assertEqual(_signature(config, features), _signature(original, features))

    def test_cuda_npz_roundtrip_preserves_arrays_and_scalar_counts(self):
        for n in (0, 4):
            match = dict(point_ids=np.arange(n * 2, dtype=np.int32)[::2],
                         uv=np.arange(n * 2, dtype=np.float32).reshape(n, 2) / 10,
                         camera_z=np.full(n, 1.125, dtype=np.float32),
                         depth_error=np.full(n, -0.0, dtype=np.float32),
                         frustum_count=n, valid_depth_count=np.int64(n))
            path = self.root / f"geometry-{n}.npz"
            _save_cuda_geometry(path, match)
            with self.subTest(points=n), np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved.files, list(match))
                for name, value in match.items():
                    expected = np.asarray(value)
                    self.assertEqual(saved[name].dtype, expected.dtype)
                    self.assertEqual(saved[name].shape, expected.shape)
                    np.testing.assert_array_equal(saved[name], expected)
                    self.assertEqual(saved[name].tobytes(), expected.tobytes())

    def test_invalid_device_forms_are_rejected(self):
        for device in (None, True, 1, "", "mps", "cpu:0", "cuda:", "cuda:-1", "cuda:00", "cuda:01"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "geometry_device"):
                validate_config(dict(self.config, geometry_device=device))
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_cpu_validation_does_not_probe_cuda(self):
        with patch("torch.cuda.is_available", side_effect=AssertionError("CUDA probe")):
            self.assertEqual(validate_geometry_device("cpu", check_available=True), "cpu")

    def test_unavailable_cuda_fails_before_full_cache_output(self):
        roots = [self.root / name for name in ("raw", "registered", "sources", "output", "hub")]
        for device, available, count in (("cuda", False, 0), ("cuda:2", True, 2)):
            with self.subTest(device=device), \
                    patch("torch.cuda.is_available", return_value=available), \
                    patch("torch.cuda.device_count", return_value=count), \
                    patch("aligned_data.full.inventory_raw") as inventory:
                with self.assertRaisesRegex(ValueError, "geometry_device"):
                    cache_all(*roots, device="cpu", geometry_device=device)
                inventory.assert_not_called()
                self.assertFalse(roots[3].exists())

    def test_cli_forwards_geometry_device_separately_from_teacher(self):
        args = ["cache-all"]
        for name in ("raw-root", "registered-root", "room-cache-root", "output-root", "torch-hub"):
            args.extend(["--" + name, str(self.root / name)])
        args.extend(["--device", "cpu", "--geometry-device", "cuda:2", "--teacher-batch-size", "4",
                     "--aggregation-device", "auto", "--areas", "1", "2", "3", "4", "6"])
        with contextlib.redirect_stdout(io.StringIO()), \
                patch("aligned_data.full.cache_all", return_value={}) as build:
            main(args)
        self.assertEqual(build.call_args.kwargs, dict(device="cpu", geometry_device="cuda:2",
                         teacher_batch_size=4, aggregation_device="auto", areas=[1, 2, 3, 4, 6]))


if __name__ == "__main__":
    unittest.main()
