import tempfile
import unittest
from unittest.mock import patch
import json
import os
from pathlib import Path
import subprocess
import sys
import weakref

import numpy as np
from PIL import Image
import torch

from aligned_data import AlignedTeacherCache
from aligned_data.config import load_config, sha256, validate_config
from aligned_data.geometry import project_visible
from aligned_data.pipeline import build, build_features, build_geometry
from aligned_data.verify import verify_cache


def _make_scene(tmp_path):
    room = tmp_path / "room"
    registered = tmp_path / "area_3"
    room.mkdir()
    for folder in ("rgb", "depth", "pose"):
        (registered / "data" / folder).mkdir(parents=True)
    arrays = dict(xyz=np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [2, 2, 1], [-1, 0, 1]], np.float32),
                  rgb=np.zeros((5, 3), np.uint8), labels=np.zeros(5, np.int64), instance=np.zeros(5, np.int64))
    for name, array in arrays.items():
        np.save(room / (name + ".npy"), array)
    hashes = {name + ".npy": sha256(room / (name + ".npy")) for name in arrays}
    (room / "metadata.json").write_text(json.dumps(dict(source=dict(room_id="Area_3/office_10"),
                                                      num_points=5, cache_sha256=hashes)))
    for frame in range(2):
        prefix = f"camera_test_office_10_frame_{frame:03d}_domain_"
        Image.new("RGB", (4, 3), (50 + frame, 30, 10)).save(registered / "data/rgb" / (prefix + "rgb.png"))
        Image.fromarray(np.full((3, 4), 512, np.uint16)).save(registered / "data/depth" / (prefix + "depth.png"))
        (registered / "data/pose" / (prefix + "pose.json")).write_text(json.dumps(
            dict(camera_rt_matrix=np.eye(4)[:3].tolist(), camera_k_matrix=np.eye(3).tolist())))
    return validate_config(dict(room_id="Area_3/office_10", room_cache=str(room),
                                registered_root=str(registered), output_root=str(tmp_path / "targets"),
                                torch_hub=str(tmp_path / "hub"), image_size=28, device="cpu", chunk_points=2))


def _fake_extract(model, path, config):
    offset = 1 if "_001_" in str(path) else 0
    return torch.arange(384 * 4).reshape(1, 384, 2, 2).float() + 1 + offset, (4, 3)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="aligned-data-test-")
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)
        self.scene = _make_scene(self.tmp_path)
        for name, replacement in (
                ("load_teacher", lambda config: object()),
                ("teacher_metadata", lambda model, config: dict(requires_grad=False, eval_mode=True)),
                ("extract_map", _fake_extract)):
            patched = patch("aligned_data.pipeline." + name, replacement)
            patched.start()
            self.addCleanup(patched.stop)

    def test_full_two_stage_pipeline_independent_verification_and_reuse(self):
        scene = self.scene
        geometry = build_geometry(scene)
        assert len(geometry["views"]) == 2
        assert geometry["views"][0]["visible_points"] == 4
        assert not (Path(scene["output_root"]) / "feature_maps").exists()
        before = sha256(Path(scene["output_root"]) / "geometry.json")
        metadata = build_features(scene)
        assert metadata["valid_points"] == 4 and metadata["coverage"] == .8
        result = verify_cache(scene["output_root"], scene["room_cache"])
        assert result["status"] == "PASS" and result["independent_points"] == 4
        assert build(scene) == metadata
        assert sha256(Path(scene["output_root"]) / "geometry.json") == before
        gathered = AlignedTeacherCache(scene["output_root"], scene["room_cache"]).gather([4, 2, 2])
        np.testing.assert_array_equal(gathered["valid_mask"], [False, True, True])
        np.testing.assert_array_equal(gathered["view_counts"], [0, 2, 2])


    def test_cuda_projector_is_reused_per_room_and_released_before_features(self):
        events, references = [], []

        class FakeProjector:
            def __init__(self, xyz, device):
                events.append(("init", device))
                references.append(weakref.ref(self))
                self.xyz = xyz
                self.fallback_count = 0

            def project_visible(self, rt, k, depth, tolerance):
                events.append("view")
                self.fallback_count += 1
                return project_visible(self.xyz, rt, k, depth, tolerance)

        def load_teacher(config):
            self.assertEqual(len(references), 1)
            self.assertIsNone(references[0]())
            return object()

        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2), \
                patch("aligned_data.geometry_cuda.CudaRoomProjector", FakeProjector), \
                patch("aligned_data.pipeline.load_teacher", load_teacher), \
                patch("aligned_data.pipeline.project_visible", side_effect=AssertionError("CPU dispatch")), \
                patch("builtins.print") as progress:
            metadata = build(dict(self.scene, geometry_device="cuda:1"))
        self.assertEqual(json.loads(progress.call_args_list[0].args[0]), dict(
            stage="geometry_start", room_id=self.scene["room_id"], geometry_device="cuda:1", total=2))
        self.assertEqual(events, [("init", "cuda:1"), "view", "view"])
        self.assertEqual(metadata["valid_points"], 4)
        geometry = json.loads((Path(self.scene["output_root"]) / "geometry.json").read_text())
        self.assertEqual(geometry["cpu_fallback_views"], 2)
        self.assertEqual(geometry["config"]["geometry_device"], "cuda:1")
        self.assertEqual(build(self.scene), metadata)

    def test_cpu_cache_reuses_under_cuda_request_without_loading_projector(self):
        metadata = build(self.scene)
        output = Path(self.scene["output_root"])
        before = {p.relative_to(output): (sha256(p), p.stat().st_mtime_ns)
                  for p in output.rglob("*") if p.is_file()}
        with patch("torch.cuda.is_available", side_effect=AssertionError("CUDA check")), \
                patch("aligned_data.geometry_cuda.CudaRoomProjector", side_effect=AssertionError("CUDA allocation")):
            self.assertEqual(build(dict(self.scene, geometry_device="cuda:1")), metadata)
        after = {p.relative_to(output): (sha256(p), p.stat().st_mtime_ns)
                 for p in output.rglob("*") if p.is_file()}
        self.assertEqual(after, before)
        self.assertNotIn("geometry_device", metadata["config"])
        geometry = json.loads((output / "geometry.json").read_text())
        self.assertNotIn("cpu_fallback_views", geometry)

    def test_cuda_allocation_failure_leaves_no_geometry_output(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1), \
                patch("aligned_data.geometry_cuda.CudaRoomProjector", side_effect=RuntimeError("allocation failed")):
            with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                build_geometry(dict(self.scene, geometry_device="cuda:0"))
        self.assertFalse(Path(self.scene["output_root"]).exists())

    def test_features_requires_completed_geometry(self):
        scene = self.scene
        with self.assertRaises(FileNotFoundError):
            build_features(scene)


    def test_different_geometry_settings_rejected(self):
        scene = self.scene
        build_geometry(scene)
        with self.assertRaisesRegex(ValueError, "different configuration"):
            build_geometry(dict(scene, depth_tolerance_m=.1))


    def test_changed_source_view_rejected(self):
        scene = self.scene
        geometry = build_geometry(scene)
        Image.new("RGB", (4, 3), (0, 0, 0)).save(geometry["views"][0]["rgb"])
        with self.assertRaisesRegex(ValueError, "source changed"):
            build_features(scene)


    def test_partial_geometry_cannot_be_overwritten(self):
        scene = self.scene
        root = Path(scene["output_root"])
        root.mkdir()
        (root / "GEOMETRY_STARTED.json").write_text("{}")
        with self.assertRaises(FileExistsError):
            build_geometry(scene)


    def test_partial_features_cannot_be_overwritten(self):
        build_geometry(self.scene)
        output = Path(self.scene["output_root"]) / "teacher_features.npy"
        output.write_bytes(b"existing artifact")
        with self.assertRaises(FileExistsError):
            build_features(self.scene)
        self.assertEqual(output.read_bytes(), b"existing artifact")

    def test_split_excludes_validation(self):
        scene = self.scene
        tmp_path = self.tmp_path
        split = tmp_path / "split.json"
        split.write_text(json.dumps(dict(train_pool=[scene["room_id"]], val=[scene["room_id"]], test=[])))
        with self.assertRaisesRegex(ValueError, "validation/test"):
            build_geometry(dict(scene, split_path=str(split)))


    def test_config_relative_paths_and_environment(self):
        scene = self.scene
        tmp_path = self.tmp_path
        environment = patch.dict(os.environ, {"ALIGNED_TEST_ROOM": scene["room_cache"]})
        environment.start()
        self.addCleanup(environment.stop)
        value = dict(scene, room_cache="${ALIGNED_TEST_ROOM}", output_root="relative-targets")
        path = tmp_path / "config.json"
        path.write_text(json.dumps(value))
        loaded = load_config(path)
        assert loaded["room_cache"] == scene["room_cache"]
        assert loaded["output_root"] == str(tmp_path / "relative-targets")
        with self.assertRaisesRegex(ValueError, "Unresolved environment"):
            validate_config(dict(scene, room_cache="${ALIGNED_MISSING_TEST_VAR}"))


    def test_cli_geometry_in_fresh_process(self):
        scene = self.scene
        tmp_path = self.tmp_path
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(scene))
        result = subprocess.run([sys.executable, "-m", "aligned_data", "geometry", "--config", str(config_path)],
                                env=os.environ.copy(), capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert (Path(scene["output_root"]) / "geometry.json").is_file()

if __name__ == "__main__":
    unittest.main()
