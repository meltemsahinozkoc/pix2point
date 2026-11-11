"""Point identity, dense-cache gather, and official evaluation coverage."""
import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from ditr_dgcnn.cache import AlignedTeacherCache, sha256
from ditr_dgcnn.data import CachedS3DISBlocks, S3DISRoomFragments
from ditr_dgcnn._vendor.data.s3dis import CLASSES, make_sample
from pointcept.datasets.builder import DATASETS
from pointcept.datasets.utils import point_collate_fn, collate_fn


def write_room(root, room_id, n=29):
    path = root / "rooms" / room_id
    path.mkdir(parents=True)
    ids = np.arange(n)
    arrays = dict(xyz=np.c_[ids * .11, (ids % 4) * .3, (ids % 6) * .2].astype(np.float64),
                  rgb=np.c_[ids, ids + 50, ids + 100].astype(np.uint8),
                  labels=(ids % 13).astype(np.int64), instance=np.zeros(n, np.int32))
    for name, array in arrays.items():
        np.save(path / (name + ".npy"), array)
    metadata = dict(source=dict(room_id=room_id), num_points=n, class_names=CLASSES,
                    cache_sha256={name + ".npy": sha256(path / (name + ".npy")) for name in arrays})
    (path / "metadata.json").write_text(json.dumps(metadata))
    return path


def write_teacher(root, room_path, room_id):
    n = json.loads((room_path / "metadata.json").read_text())["num_points"]
    root.mkdir()
    valid = np.arange(n) % 3 != 0
    features = np.zeros((n, 384), np.float16)
    features[np.flatnonzero(valid), np.flatnonzero(valid)] = 1
    arrays = dict(teacher_features=features, valid_mask=valid,
                  view_counts=valid.astype(np.uint16), point_ids=np.arange(n, dtype=np.int32))
    for name, array in arrays.items():
        np.save(root / (name + ".npy"), array)
    metadata = dict(schema_version=1, room_id=room_id, num_points=n, feature_dim=384,
                    valid_points=int(valid.sum()),
                    source_metadata_sha256=sha256(room_path / "metadata.json"),
                    source_room_sha256={name: sha256(room_path / name) for name in
                                        ("xyz.npy", "rgb.npy", "labels.npy", "instance.npy")},
                    artifact_sha256={name + ".npy": sha256(root / (name + ".npy")) for name in arrays})
    (root / "metadata.json").write_text(json.dumps(metadata))
    verification = dict(status="PASS", room_id=room_id, metadata_sha256=sha256(root / "metadata.json"))
    (root / "verification.json").write_text(json.dumps(verification))
    return root


class CachedDatasetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="ditr-data-test-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "s3dis"
        self.train = ["Area_3/office_10", "Area_3/hallway_5"]
        self.val = ["Area_3/office_9"]
        self.room_paths = {name: write_room(self.source, name) for name in self.train + self.val}
        self.teacher = write_teacher(self.root / "office10-teacher", self.room_paths[self.train[0]], self.train[0])
        self.split = self.root / "split.json"
        self.split.write_text(json.dumps(dict(train_pool=self.train, val=self.val, test=["Area_5/office_1"])))
        self.common = dict(room_cache_root=str(self.source), split_path=str(self.split))

    def blocks(self, **kwargs):
        defaults = dict(self.common, rooms=[self.train[0]], phase="distill",
                        teacher_roots={self.train[0]: str(self.teacher)}, npoints=40,
                        samples_per_epoch=6, block_size=1.5, voxel_size=.02, seed=13)
        defaults.update(kwargs)
        return CachedS3DISBlocks(**defaults)

    def fragments(self, **kwargs):
        defaults = dict(self.common, rooms=self.val, max_points=4, block_size=1.5)
        defaults.update(kwargs)
        return S3DISRoomFragments(**defaults)

    def test_registry_and_pinned_sampler_source(self):
        self.assertIs(DATASETS.get("CachedS3DISBlocks"), CachedS3DISBlocks)
        self.assertIs(DATASETS.get("S3DISRoomFragments"), S3DISRoomFragments)
        import ditr_dgcnn._vendor.data.s3dis as source
        path = Path(source.__file__)
        provenance = json.loads(path.with_name("provenance.json").read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), provenance["sha256"])
        self.assertEqual(provenance["commit"], "259b741f3dc628ec3f57980e3d44384c064caebc")

    def test_exact_meltem_sample_then_dense_gather(self):
        dataset = self.blocks()
        with patch.object(dataset, "_sample_seed", return_value=123):
            actual = dataset[0]
        room = dataset._get_room(self.train[0])
        expected, labels, info = make_sample(room, n=40, block=1.5, voxel=.02, seed=123)
        np.testing.assert_array_equal(actual["feat"], expected)
        np.testing.assert_array_equal(actual["coord"], expected[:, :3])
        np.testing.assert_array_equal(actual["segment"], labels)
        np.testing.assert_array_equal(actual["point_ids"], info["indices"])
        teacher = AlignedTeacherCache(self.teacher).gather(info["indices"])
        np.testing.assert_array_equal(actual["teacher_features"], teacher["teacher_features"])
        np.testing.assert_array_equal(actual["valid_mask"], teacher["valid_mask"])
        self.assertTrue(info["with_replacement"])
        self.assertIsInstance(room.xyz, np.memmap)
        self.assertIsInstance(room.rgb, np.memmap)

    def test_source_and_teacher_validation_once_per_process(self):
        dataset = self.blocks()
        with patch("ditr_dgcnn.data.AlignedTeacherCache", wraps=AlignedTeacherCache) as constructor:
            dataset[0]
            dataset[1]
            self.assertEqual(constructor.call_count, 1)
            with patch("ditr_dgcnn.data.os.getpid", return_value=os.getpid() + 1):
                dataset[2]
            self.assertEqual(constructor.call_count, 2)

    def test_corrupt_source_rejected_before_sampling(self):
        dataset = self.blocks()
        path = self.room_paths[self.train[0]] / "xyz.npy"
        xyz = np.load(path)
        xyz[[0, 1]] = xyz[[1, 0]]
        np.save(path, xyz)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            dataset[0]

    def test_corrupt_teacher_rejected_before_sampling(self):
        dataset = self.blocks()
        path = self.teacher / "teacher_features.npy"
        features = np.load(path)
        features[1, 1] = .5
        np.save(path, features)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            dataset[0]

    def test_missing_targets_filtered_only_for_distillation(self):
        index = self.root / "no-views-index.json"
        index.write_text(json.dumps(dict(rooms=[dict(room_id=self.train[1], status="NO_REGISTERED_VIEWS")])))
        with self.assertRaisesRegex(ValueError, "NO_REGISTERED_VIEWS"):
            self.blocks(rooms=self.train, teacher_index=str(index))
        with warnings.catch_warnings(record=True) as emitted:
            dataset = self.blocks(rooms=self.train, teacher_index=str(index),
                                  allow_missing_teacher_rooms=True)
        self.assertEqual(dataset.room_ids, self.train[:1])
        self.assertEqual(dataset.excluded_rooms[0]["room_id"], self.train[1])
        self.assertEqual(len(emitted), 1)
        with self.assertRaisesRegex(ValueError, "missing or unverified teacher targets"):
            self.blocks(rooms=self.train)
        fine = self.blocks(phase="finetune", rooms=self.train)
        self.assertEqual(fine.room_ids, self.train)
        sample = fine[1]
        self.assertNotIn("teacher_features", sample)
        self.assertNotIn("valid_mask", sample)

    def test_split_and_transform_boundaries(self):
        for overrides in (dict(rooms=self.val), dict(rooms=["Area_5/office_1"]),
                          dict(phase="val", rooms=self.train), dict(transform=[dict(type="RandomDropout")])):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.blocks(**overrides)

    def test_explicit_distillation_subset_keeps_supervised_pool(self):
        manifest = json.loads(self.split.read_text())
        manifest["distill_train"] = self.train[:1]
        self.split.write_text(json.dumps(manifest))
        self.assertEqual(self.blocks().room_ids, self.train[:1])
        self.assertEqual(self.blocks(phase="finetune", rooms=self.train).room_ids, self.train)
        with self.assertRaisesRegex(ValueError, "outside the distill split"):
            self.blocks(rooms=self.train, allow_missing_teacher_rooms=True)

    def test_direct_supervised_loader_enforces_labeled_subset(self):
        manifest = json.loads(self.split.read_text())
        manifest["labeled_train"] = self.train[:1]
        self.split.write_text(json.dumps(manifest))
        self.assertEqual(self.blocks(phase="finetune").room_ids, self.train[:1])
        with self.assertRaisesRegex(ValueError, "outside the train split"):
            self.blocks(phase="finetune", rooms=self.train)
        self.assertEqual(self.blocks().room_ids, self.train[:1])

    def test_selected_distillation_subset_still_requires_its_teacher(self):
        manifest = json.loads(self.split.read_text())
        manifest["distill_train"] = self.train[1:]
        self.split.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "missing or unverified teacher targets"):
            self.blocks(rooms=self.train[1:])
        with self.assertRaisesRegex(ValueError, "outside the distill split"):
            self.blocks()

    def test_supervised_rooms_outside_area3_need_no_teacher(self):
        rooms = [f"Area_{area}/office_1" for area in (1, 2, 4, 6)]
        for room_id in rooms:
            write_room(self.source, room_id)
        manifest = json.loads(self.split.read_text())
        manifest["train_pool"] = rooms
        self.split.write_text(json.dumps(manifest))
        dataset = self.blocks(phase="finetune", rooms=rooms, teacher_roots=None)
        for index, room_id in enumerate(rooms):
            sample = dataset[index]
            self.assertEqual(sample["room_id"], room_id)
            self.assertNotIn("teacher_features", sample)
            self.assertNotIn("valid_mask", sample)

    def test_unused_heldout_errors_fail_before_dataset_selection(self):
        manifest = json.loads(self.split.read_text())
        for overrides in (dict(test="Area_5/office_1"), dict(test=[self.train[0]]),
                          dict(class_names=CLASSES[::-1])):
            self.split.write_text(json.dumps(dict(manifest, **overrides)))
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.blocks()
            with self.subTest(fragments=overrides), self.assertRaises(ValueError):
                self.fragments()

    def test_test_rooms_cannot_enter_training_or_validation(self):
        test_room = "Area_5/office_1"
        for phase in ("distill", "finetune", "val"):
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "outside"):
                self.blocks(phase=phase, rooms=[test_room])
        with self.assertRaisesRegex(ValueError, "outside the val split"):
            self.fragments(rooms=[test_room])
        with self.assertRaisesRegex(ValueError, "phase must be"):
            self.blocks(phase="test", rooms=[test_room])
        for split in ("train", "distill"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "must be val or test"):
                self.fragments(split=split)

    def test_validation_fixed_and_training_seeded(self):
        val = self.blocks(phase="val", rooms=self.val, npoints=8)
        np.testing.assert_array_equal(val[0]["point_ids"], val[0]["point_ids"])
        self.assertNotIn("valid_mask", val[0])
        a, b = self.blocks(npoints=8), self.blocks(npoints=8)
        first_a, first_b = a[0], b[0]
        second_a, second_b = a[0], b[0]
        np.testing.assert_array_equal(first_a["point_ids"], first_b["point_ids"])
        np.testing.assert_array_equal(second_a["point_ids"], second_b["point_ids"])
        self.assertFalse(np.array_equal(first_a["point_ids"], second_a["point_ids"]))

    def test_official_collate_preserves_teacher_alignment_and_offsets(self):
        dataset = self.blocks()
        a, b = dataset[0], dataset[1]
        batch = point_collate_fn([a, b], mix_prob=0)
        np.testing.assert_array_equal(batch["offset"], [40, 80])
        ids = batch["point_ids"].numpy()
        expected = AlignedTeacherCache(self.teacher).gather(ids)
        np.testing.assert_array_equal(batch["teacher_features"], expected["teacher_features"])
        np.testing.assert_array_equal(batch["valid_mask"], expected["valid_mask"])
        self.assertEqual(tuple(batch["feat"].shape), (80, 6))

    def test_index_hashes_and_override_mapping(self):
        index = self.root / "index.json"
        row = dict(room_id=self.train[0], status="VERIFIED", root=str(self.teacher),
                   metadata_sha256=sha256(self.teacher / "metadata.json"),
                   verification_sha256=sha256(self.teacher / "verification.json"))
        index.write_text(json.dumps(dict(rooms=[row, dict(room_id=self.train[1], status="NO_REGISTERED_VIEWS")])))
        dataset = self.blocks(teacher_roots=None, teacher_index=str(index))
        self.assertEqual(dataset[0]["teacher_features"].shape, (40, 384))
        row["verification_sha256"] = "0" * 64
        index.write_text(json.dumps(dict(rooms=[row])))
        with self.assertRaisesRegex(ValueError, "verification_sha256 mismatch"):
            self.blocks(teacher_roots=None, teacher_index=str(index))
        self.blocks(teacher_index=str(index))  # explicit path overrides the index row

    def test_relative_index_roots_and_relocated_arrays(self):
        relocated = self.root / "another disk with spaces"
        relocated.mkdir()
        source = relocated / "source"
        teacher = relocated / "cache"
        shutil.copytree(self.source, source)
        shutil.copytree(self.teacher, teacher)
        index = relocated / "index.json"
        index.write_text(json.dumps(dict(rooms=[dict(
            room_id=self.train[0], status="VERIFIED", root="cache",
            metadata_sha256=sha256(teacher / "metadata.json"),
            verification_sha256=sha256(teacher / "verification.json"),
        )])))
        dataset = self.blocks(room_cache_root=str(source), teacher_roots=None,
                              teacher_index=str(index))
        with patch.object(dataset, "_sample_seed", return_value=123):
            actual = dataset[0]
        expected = AlignedTeacherCache(teacher, source / "rooms" / self.train[0])
        np.testing.assert_array_equal(actual["teacher_features"],
                                      expected.gather(actual["point_ids"])["teacher_features"])
        self.assertEqual(sha256(teacher / "metadata.json"), sha256(self.teacher / "metadata.json"))

    def test_duplicate_index_room_rejected_across_statuses(self):
        index = self.root / "duplicate-index.json"
        index.write_text(json.dumps(dict(rooms=[
            dict(room_id=self.train[0], status="NO_REGISTERED_VIEWS"),
            dict(room_id=self.train[0], status="VERIFIED", root=str(self.teacher)),
        ])))
        with self.assertRaisesRegex(ValueError, "duplicate teacher index room"):
            self.blocks(teacher_index=str(index))

    def test_eval_unique_complete_coverage_and_matching_features(self):
        dataset = self.fragments()
        item = dataset[0]
        self.assertEqual(dataset.get_data_name(0), "Area_3__office_9")
        self.assertEqual(item["name"], "Area_3__office_9")
        self.assertFalse(item["smoke"])
        self.assertTrue(item["unique_coverage_verified"])
        room = dataset._get_room(self.val[0])
        indices = np.concatenate([fragment["index"].numpy() for fragment in item["fragment_list"]])
        np.testing.assert_array_equal(np.bincount(indices), np.ones(len(room), dtype=np.int64))
        for fragment in item["fragment_list"]:
            self.assertGreater(len(fragment["index"]), 0)
            self.assertLessEqual(len(fragment["index"]), 4)
            ids = fragment["point_ids"].numpy()
            np.testing.assert_array_equal(ids, fragment["index"])
            np.testing.assert_allclose(fragment["feat"][:, 3:], room.rgb[ids] / 255., atol=1e-7)
            np.testing.assert_array_equal(fragment["coord"], fragment["feat"][:, :3])
            self.assertTrue(np.all(np.ptp(room.xyz[ids, :2], axis=0) <= 1.5))
            collated = collate_fn([fragment])
            self.assertEqual(collated["offset"][-1], len(ids))
        np.testing.assert_array_equal(item["segment"], room.labels)
        self.assertEqual(item["coverage_fraction"], 1)

    def test_area5_test_fragments_cover_every_original_point(self):
        room_id = "Area_5/office_1"
        path = write_room(self.source, room_id)
        dataset = self.fragments(rooms=[room_id], split="test")
        item = dataset[0]
        self.assertEqual(dataset.split, "test")
        self.assertEqual(item["name"], "Area_5__office_1")
        self.assertFalse(item["smoke"])
        self.assertTrue(item["unique_coverage_verified"])
        ids = np.concatenate([part["point_ids"].numpy() for part in item["fragment_list"]])
        np.testing.assert_array_equal(np.sort(ids), np.arange(29))
        np.testing.assert_array_equal(item["segment"], np.load(path / "labels.npy"))
        self.assertEqual(item["coverage_fraction"], 1)

    def test_eval_chunks_mix_the_cell_deterministically_without_duplicates(self):
        path = self.room_paths[self.val[0]]
        side = np.linspace(0, 1.4, 20)
        x, y = np.meshgrid(side, side)
        xyz = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        arrays = dict(xyz=xyz, rgb=np.zeros((len(xyz), 3), np.uint8),
                      labels=np.zeros(len(xyz), np.int64), instance=np.zeros(len(xyz), np.int32))
        for name, array in arrays.items():
            np.save(path / (name + ".npy"), array)
        metadata = json.loads((path / "metadata.json").read_text())
        metadata["num_points"] = len(xyz)
        metadata["cache_sha256"] = {name + ".npy": sha256(path / (name + ".npy")) for name in arrays}
        (path / "metadata.json").write_text(json.dumps(metadata))
        first = self.fragments(max_points=20)[0]
        second = self.fragments(max_points=20)[0]
        other_seed = self.fragments(max_points=20, seed=1)[0]
        ids = np.concatenate([part["point_ids"].numpy() for part in first["fragment_list"]])
        np.testing.assert_array_equal(np.bincount(ids), np.ones(len(xyz), np.int64))
        self.assertEqual(len(first["fragment_list"]), 20)
        for a, b in zip(first["fragment_list"], second["fragment_list"]):
            np.testing.assert_array_equal(a["point_ids"], b["point_ids"])
            # Each chunk spans both XY axes, rather than a contiguous thin strip.
            self.assertTrue(np.all(np.ptp(xyz[a["point_ids"], :2], axis=0) > .7))
        self.assertFalse(np.array_equal(first["fragment_list"][0]["point_ids"],
                                        other_seed["fragment_list"][0]["point_ids"]))

    def test_eval_explicit_smoke_subset_preserves_original_ids(self):
        item = self.fragments(smoke_max_points=7)[0]
        self.assertTrue(item["smoke"])
        self.assertEqual(item["evaluated_points"], 7)
        self.assertEqual(item["original_num_points"], 29)
        indices = np.concatenate([fragment["index"].numpy() for fragment in item["fragment_list"]])
        np.testing.assert_array_equal(np.bincount(indices), np.ones(7, dtype=np.int64))
        for fragment in item["fragment_list"]:
            np.testing.assert_array_equal(item["original_point_ids"][fragment["index"]],
                                          fragment["point_ids"])
        original_labels = np.load(self.room_paths[self.val[0]] / "labels.npy")
        np.testing.assert_array_equal(item["segment"], original_labels[item["original_point_ids"]])

    def test_loop_and_worker_seed_reproducibility(self):
        sharing = torch.multiprocessing.get_sharing_strategy()
        torch.multiprocessing.set_sharing_strategy("file_system")
        self.addCleanup(torch.multiprocessing.set_sharing_strategy, sharing)
        a = self.blocks(npoints=8, samples_per_epoch=4, loop=2)
        self.assertEqual(len(a), 8)
        def collect():
            loader = torch.utils.data.DataLoader(self.blocks(npoints=8, samples_per_epoch=4),
                                                 batch_size=1, num_workers=2,
                                                 generator=torch.Generator().manual_seed(90),
                                                 collate_fn=collate_fn)
            return [batch["point_ids"].numpy().copy() for batch in loader]
        one, two = collect(), collect()
        for a, b in zip(one, two):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
