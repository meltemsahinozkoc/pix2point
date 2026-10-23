from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image

from aligned_data.teacher import extract_map, sample_features
from aligned_data.verify import numpy_bilinear


class TeacherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="aligned-data-test-")
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def test_sampling_matches_independent_reference_on_rectangular_image(self):
        rng = np.random.default_rng(2)
        array = rng.normal(size=(3, 37, 37)).astype(np.float32)
        uv = np.vstack([rng.uniform([0, 0], [639, 479], (200, 2)),
                        [[0, 0], [639, 479], [319.5, 239.5]]]).astype(np.float32)
        actual = sample_features(torch.from_numpy(array)[None], uv, (640, 480)).numpy()
        expected = numpy_bilinear(array, uv, (640, 480))
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


    def test_exact_patch_centers_and_empty_points(self):
        array = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
        uv = np.array([[(x + .5) * 140 / 4 - .5, (y + .5) * 70 / 3 - .5]
                       for y in range(3) for x in range(4)], np.float32)
        sampled = sample_features(torch.from_numpy(array)[None], uv, (140, 70))
        np.testing.assert_allclose(sampled.numpy().ravel(), np.arange(12), atol=2e-6)
        assert sample_features(torch.from_numpy(array)[None], np.empty((0, 2)), (140, 70)).shape == (0, 1)


    def test_extract_rgb_normalization_and_token_layout(self):
        tmp_path = self.tmp_path
        path = tmp_path / "rgb.png"
        Image.new("RGB", (8, 4), (255, 0, 128)).save(path)

        class Stub:
            def forward_features(self, value):
                assert value.shape == (1, 3, 28, 28)
                expected = (torch.tensor([1., 0., 128 / 255]) - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
                torch.testing.assert_close(value[0, :, 0, 0], expected)
                assert not torch.is_grad_enabled()
                return {"x_norm_patchtokens": torch.arange(4 * 384).reshape(1, 4, 384).float()}

        feature_map, size = extract_map(Stub(), path, dict(image_size=28, patch_size=14, feature_dim=384, device="cpu"))
        assert size == (8, 4)
        assert feature_map.shape == (1, 384, 2, 2)
        assert feature_map[0, 10, 1, 0] == 2 * 384 + 10


    def test_bad_pixel_coordinates_rejected(self):
        for uv in (np.array([1., 2.]), np.array([[np.nan, 0.]])):
            with self.assertRaises(ValueError):
                sample_features(torch.zeros(1, 3, 2, 2), uv, (20, 10))

if __name__ == "__main__":
    unittest.main()
