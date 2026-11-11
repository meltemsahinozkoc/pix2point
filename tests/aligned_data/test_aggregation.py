"""Accumulator admission and fallback checks without allocating a CUDA tensor."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from aligned_data.pipeline import _allocate_sums


class AggregationTests(unittest.TestCase):
    def setUp(self):
        for name in ("memory_reserved", "memory_allocated"):
            mocked = patch("torch.cuda." + name, return_value=0)
            mocked.start()
            self.addCleanup(mocked.stop)

    def config(self, **changes):
        return dict(device="cuda:1", aggregation_device="auto", teacher_batch_size=4,
                    chunk_points=64, **changes)

    def test_legacy_cpu_and_auto_cpu_never_query_cuda(self):
        cases = [dict(device="cuda:1", chunk_points=64),
                 dict(device="cpu", aggregation_device="auto", chunk_points=64)]
        with patch("torch.cuda.mem_get_info", side_effect=AssertionError("CUDA query")), \
                patch("torch.cuda.current_device", side_effect=AssertionError("CUDA context")):
            for config in cases:
                with self.subTest(config=config):
                    sums = _allocate_sums(config, 128, 384)
                    self.assertIsInstance(sums, np.ndarray)
                    self.assertEqual(sums.dtype, np.float32)
                    self.assertFalse(sums.any())

    def test_low_memory_uses_cpu_before_cuda_allocation(self):
        with patch("torch.cuda.mem_get_info", return_value=(0, 24 * 1024**3)), \
                patch("torch.zeros", side_effect=AssertionError("insufficient-memory allocation")):
            sums = _allocate_sums(self.config(), 128, 384)
        self.assertIsInstance(sums, np.ndarray)
        self.assertFalse(sums.any())

    def test_initial_allocation_oom_falls_back_but_other_errors_do_not(self):
        with patch("torch.cuda.mem_get_info", return_value=(24 * 1024**3, 24 * 1024**3)), \
                patch("torch.zeros", side_effect=torch.cuda.OutOfMemoryError("fixture")) as allocate:
            sums = _allocate_sums(self.config(), 128, 384)
            allocate.assert_called_once_with((128, 384), dtype=torch.float32, device=torch.device("cuda:1"))
        self.assertIsInstance(sums, np.ndarray)
        self.assertFalse(sums.any())
        with patch("torch.cuda.mem_get_info", return_value=(24 * 1024**3, 24 * 1024**3)), \
                patch("torch.zeros", side_effect=RuntimeError("device error")):
            with self.assertRaisesRegex(RuntimeError, "device error"):
                _allocate_sums(self.config(), 128, 384)

    def test_larger_teacher_batch_reserves_more_workspace(self):
        tensor = torch.zeros(128, 384)
        with patch("torch.cuda.mem_get_info", return_value=(3 * 1024**3, 24 * 1024**3)), \
                patch("torch.zeros", return_value=tensor) as allocate:
            small = _allocate_sums(dict(self.config(), teacher_batch_size=1), 128, 384)
            large = _allocate_sums(dict(self.config(), teacher_batch_size=8), 128, 384)
        self.assertIs(small, tensor)
        self.assertIsInstance(large, np.ndarray)
        allocate.assert_called_once()

    def test_prior_room_allocator_cache_can_satisfy_new_room(self):
        tensor = torch.zeros(128, 384)
        with patch("torch.cuda.mem_get_info", return_value=(0, 24 * 1024**3)), \
                patch("torch.cuda.memory_reserved", return_value=4 * 1024**3), \
                patch("torch.cuda.memory_allocated", return_value=128 * 1024**2), \
                patch("torch.zeros", return_value=tensor) as allocate:
            sums = _allocate_sums(self.config(), 128, 384)
        self.assertIs(sums, tensor)
        allocate.assert_called_once_with((128, 384), dtype=torch.float32, device=torch.device("cuda:1"))

    def test_explicit_cuda_must_match_teacher_device(self):
        for config in (dict(device="cpu", aggregation_device="cuda:0", chunk_points=64),
                       dict(self.config(), aggregation_device="cuda:0")):
            with self.subTest(config=config), \
                    patch("torch.cuda.mem_get_info", side_effect=AssertionError("CUDA query")), \
                    self.assertRaisesRegex(ValueError, "same CUDA device|teacher CUDA device"):
                _allocate_sums(config, 128, 384)


if __name__ == "__main__":
    unittest.main()
