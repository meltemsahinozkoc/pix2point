"""All-area orchestration tests; TMPDIR selects fixture storage."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aligned_data.batch import (AREA3_ROOMS, AREA3_VIEW_COUNT, NO_REGISTERED_VIEWS,
                                _output_lock, area3_layout, generate_area3, inventory_area3)
from aligned_data.config import sha256, write_json
from aligned_data.pipeline import build as real_build


class Area3BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory(prefix="area3-inventory-")
        cls.addClassCleanup(cls.fixture.cleanup)
        base = Path(cls.fixture.name)
        cls.raw = base / "raw"
        cls.registered = base / "area_3"
        for room in AREA3_ROOMS:
            annotation = cls.raw / room / "Annotations"
            annotation.mkdir(parents=True)
            (annotation / "chair_1.txt").write_text("0 0 1 20 30 40\n")
        for domain in ("rgb", "depth", "pose"):
            (cls.registered / "data" / domain).mkdir(parents=True)
            (cls.registered / "data" / domain / ".gitkeep").touch()
        visible = [room.split("/")[1] for room in AREA3_ROOMS if room not in NO_REGISTERED_VIEWS]
        for i in range(AREA3_VIEW_COUNT):
            stem = f"camera_test_{visible[i % len(visible)]}_frame_{i}"
            for domain, extension in (("rgb", "png"), ("depth", "png"), ("pose", "json")):
                (cls.registered / "data" / domain / f"{stem}_domain_{domain}.{extension}").write_bytes(b"fixture")

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="area3-batch-")
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "DB with spaces"
        self.db.mkdir()
        (self.db / "S3DIS").mkdir()
        (self.db / "S3DIS/Stanford3dDataset_v1.2").symlink_to(self.raw, target_is_directory=True)
        (self.db / "Stanford2D3DS").mkdir()
        (self.db / "Stanford2D3DS/area_3").symlink_to(self.registered, target_is_directory=True)
        self.layout = area3_layout(self.db)
        self.build_calls = []
        self.verify_calls = []
        for name, replacement in (("build", self.fake_build), ("verify_cache", self.fake_verify)):
            mocked = patch("aligned_data.batch." + name, replacement)
            mocked.start()
            self.addCleanup(mocked.stop)

    def fake_build(self, config):
        self.assertNotIn("split_path", config)
        self.build_calls.append(config)
        target = Path(config["output_root"])
        path = target / "metadata.json"
        if path.exists():
            return json.loads(path.read_text())
        source = json.loads((Path(config["room_cache"]) / "metadata.json").read_text())
        room = config["room_id"].split("/")[1]
        views = len(list((self.registered / "data/rgb").glob(f"*_{room}_frame_*_domain_rgb.png")))
        metadata = dict(room_id=config["room_id"], num_points=source["num_points"],
                        num_views=views, valid_points=1, coverage=1.0)
        write_json(path, metadata)
        return metadata

    def fake_verify(self, root, source, *, write_report=True):
        self.assertFalse(write_report)
        self.verify_calls.append((str(root), str(source)))
        meta = json.loads((Path(root) / "metadata.json").read_text())
        return dict(meta, status="PASS", counts_match=True,
                    metadata_sha256=sha256(Path(root) / "metadata.json"),
                    seconds=len(self.verify_calls))

    def run_batch(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return generate_area3(self.db, device="cpu")

    def hide(self, path):
        hidden = path.with_name(path.name + ".hidden-test")
        path.rename(hidden)
        self.addCleanup(hidden.rename, path)

    def test_complete_inventory_and_no_view_rooms(self):
        result = inventory_area3(self.raw, self.registered)
        self.assertEqual((result["num_rooms"], result["num_views"]), (23, 3704))
        self.assertEqual({row["room_id"] for row in result["rooms"] if row["num_views"] == 0}, NO_REGISTERED_VIEWS)

    def test_missing_raw_room_fails_before_output(self):
        room = self.raw / "Area_3/office_10"
        outside = self.raw / "temporary-office_10"
        room.rename(outside)
        self.addCleanup(outside.rename, room)
        with self.assertRaisesRegex(ValueError, "missing=.*office_10"):
            self.run_batch()
        self.assertFalse(self.layout["teacher_root"].exists())
        self.assertEqual(self.build_calls, [])

    def test_empty_annotations_fail_before_output(self):
        path = self.raw / "Area_3/office_10/Annotations/chair_1.txt"
        content = path.read_bytes()
        self.addCleanup(path.write_bytes, content)
        path.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Empty annotation"):
            self.run_batch()
        self.assertFalse(self.layout["teacher_root"].exists())

    def test_missing_modality_directory_fails(self):
        self.hide(self.registered / "data/depth")
        with self.assertRaisesRegex(FileNotFoundError, "depth directory missing"):
            self.run_batch()
        self.assertFalse(self.layout["teacher_root"].exists())

    def test_empty_modality_directory_fails(self):
        directory = self.registered / "data/pose"
        hidden = directory.with_name("pose-hidden-test")
        directory.rename(hidden)
        directory.mkdir()
        self.addCleanup(hidden.rename, directory)
        self.addCleanup(directory.rmdir)
        with self.assertRaisesRegex(ValueError, "pose directory is empty"):
            self.run_batch()

    def test_missing_pair_fails_with_path(self):
        self.hide(next((self.registered / "data/depth").glob("*.png")))
        with self.assertRaisesRegex(ValueError, "Unpaired registered depth"):
            self.run_batch()
        self.assertFalse(self.layout["teacher_root"].exists())

    def test_missing_complete_view_fails_count(self):
        image = next((self.registered / "data/rgb").glob("*.png"))
        stem = image.name.removesuffix("_domain_rgb.png")
        for domain, extension in (("rgb", "png"), ("depth", "png"), ("pose", "json")):
            self.hide(self.registered / "data" / domain / f"{stem}_domain_{domain}.{extension}")
        with self.assertRaisesRegex(ValueError, "expected 3704 views, found 3703"):
            self.run_batch()

    def test_unexpected_view_identity_fails(self):
        path = self.registered / "data/rgb/camera_test_unknown_1_frame_0_domain_rgb.png"
        path.write_bytes(b"bad")
        self.addCleanup(path.unlink)
        with self.assertRaisesRegex(ValueError, "Unexpected registered view identity"):
            self.run_batch()

    def test_success_counts_index_hashes_and_reuse_preserve_bytes(self):
        first = self.run_batch()
        self.assertTrue(first["complete"])
        self.assertEqual(first["summary"], dict(num_rooms=23, verified_rooms=21,
            no_registered_views=2, num_views=3704, num_points=23, valid_points=21))
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in self.layout["teacher_root"].rglob("*.json")}
        again = self.run_batch()
        self.assertEqual(first, again)
        self.assertEqual(len(self.build_calls), 42)
        self.assertEqual(len(self.verify_calls), 42)
        for path, value in before.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), value)
        for row in first["rooms"]:
            self.assertTrue((Path(row["room_cache"]) / "xyz.npy").is_file())
            if row["status"] == "VERIFIED":
                self.assertEqual(row["verification_sha256"], sha256(Path(row["root"]) / "verification.json"))
                self.assertEqual(row["metadata_sha256"], sha256(Path(row["root"]) / "metadata.json"))
            else:
                self.assertNotIn("root", row)

    def test_build_failure_publishes_no_index(self):
        with patch("aligned_data.batch.build", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(ValueError, "Area_3/WC_1.*fixture failure"):
                self.run_batch()
        self.assertFalse(self.layout["index"].exists())

    def test_prior_index_preserved_on_failure(self):
        self.run_batch()
        before = self.layout["index"].read_bytes()
        with patch("aligned_data.batch.build", side_effect=ValueError("conflicting config")):
            with self.assertRaisesRegex(ValueError, "conflicting config"):
                self.run_batch()
        self.assertEqual(self.layout["index"].read_bytes(), before)

    def test_changed_annotation_order_is_rejected(self):
        self.run_batch()
        path = self.raw / "Area_3/WC_1/Annotations/chair_1.txt"
        before = path.read_bytes()
        self.addCleanup(path.write_bytes, before)
        path.write_text("1 0 1 20 30 40\n")
        with self.assertRaisesRegex(ValueError, "annotation source changed"):
            self.run_batch()

    def test_partial_geometry_preserved_by_real_pipeline(self):
        target = self.layout["teacher_root"] / "WC_1"
        target.mkdir(parents=True)
        marker = target / "GEOMETRY_STARTED.json"
        marker.write_text("unfinished")
        with patch("aligned_data.batch.build", side_effect=real_build):
            with self.assertRaisesRegex(ValueError, "WC_1"):
                self.run_batch()
        self.assertEqual(marker.read_text(), "unfinished")
        self.assertFalse(self.layout["index"].exists())

    def test_stale_verification_is_not_overwritten(self):
        self.run_batch()
        self.layout["index"].unlink()
        path = self.layout["teacher_root"] / "WC_1/verification.json"
        old = json.loads(path.read_text())
        old["metadata_sha256"] = "wrong"
        path.write_text(json.dumps(old))
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "verification does not match"):
            self.run_batch()
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(self.layout["index"].exists())

    def test_concurrent_generation_rejected_and_lock_released(self):
        with _output_lock(self.layout["teacher_root"]):
            with self.assertRaisesRegex(FileExistsError, "already running"):
                self.run_batch()
        self.assertEqual(self.build_calls, [])
        self.assertTrue(self.run_batch()["complete"])


if __name__ == "__main__":
    unittest.main()
