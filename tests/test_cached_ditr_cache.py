import tempfile
import unittest
import json
from pathlib import Path

import numpy as np

from ditr_dgcnn.cache import AlignedTeacherCache, sha256


def _make_dense(tmp_path):
    room, cache = tmp_path / "room", tmp_path / "cache"
    room.mkdir()
    cache.mkdir()
    n = 5
    arrays = dict(xyz=np.arange(n * 3, dtype=np.float32).reshape(n, 3),
                  rgb=np.zeros((n, 3), dtype=np.uint8), labels=np.zeros(n, dtype=np.int64),
                  instance=np.zeros(n, dtype=np.int64))
    for name, array in arrays.items():
        np.save(room / (name + ".npy"), array)
    hashes = {name + ".npy": sha256(room / (name + ".npy")) for name in arrays}
    (room / "metadata.json").write_text(json.dumps(dict(source=dict(room_id="Area_3/office_10"),
                                                       num_points=n, cache_sha256=hashes)))
    f = np.zeros((n, 384), np.float16)
    f[0, 0] = 1
    f[2, 1] = 1
    values = dict(teacher_features=f, point_ids=np.arange(n, dtype=np.int32),
                  view_counts=np.array([1, 0, 2, 0, 0], np.uint16),
                  valid_mask=np.array([1, 0, 1, 0, 0], bool))
    for name, array in values.items():
        np.save(cache / (name + ".npy"), array)
    metadata = dict(schema_version=1, room_id="Area_3/office_10", num_points=n, feature_dim=384,
                    source_room_sha256=hashes, source_metadata_sha256=sha256(room / "metadata.json"),
                    artifact_sha256={name + ".npy": sha256(cache / (name + ".npy")) for name in values})
    (cache / "metadata.json").write_text(json.dumps(metadata))
    return room, cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="aligned-data-test-")
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)
        self.dense = _make_dense(self.tmp_path)

    def test_shuffled_duplicate_and_invalid_rows_keep_identity(self):
        dense = self.dense
        room, root = dense
        cache = AlignedTeacherCache(root, room_cache=room)
        batch = cache.gather([2, 0, 2, 1])
        np.testing.assert_array_equal(batch["valid_mask"], [True, True, True, False])
        np.testing.assert_array_equal(batch["teacher_features"][:, :2], [[0, 1], [1, 0], [0, 1], [0, 0]])
        assert batch["teacher_features"].dtype == np.float32
        assert cache.gather([])["teacher_features"].shape == (0, 384)


    def test_bad_ids_rejected(self):
        dense = self.dense
        for ids, error in (([-1], IndexError), ([5], IndexError),
                           (np.array([2**64-1], np.uint64), IndexError),
                           ([1.0], TypeError), ([True], TypeError), ([[1]], ValueError)):
            with self.assertRaises(error):
                AlignedTeacherCache(dense[1]).gather(ids)


    def test_actual_source_identity_checked(self):
        dense = self.dense
        room, root = dense
        xyz = np.load(room / "xyz.npy")
        xyz[[0, 1]] = xyz[[1, 0]]
        np.save(room / "xyz.npy", xyz)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            AlignedTeacherCache(root, room_cache=room)


    def test_source_metadata_identity_checked(self):
        dense = self.dense
        room, root = dense
        (room / "metadata.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "metadata.json SHA256"):
            AlignedTeacherCache(root, room_cache=room)


    def test_dense_corruption_and_id_reordering_rejected(self):
        dense = self.dense
        _, root = dense
        ids = np.load(root / "point_ids.npy")
        ids[[0, 1]] = ids[[1, 0]]
        np.save(root / "point_ids.npy", ids)
        with self.assertRaisesRegex(ValueError, "original row indices"):
            AlignedTeacherCache(root)


    def test_artifact_hash_failure_is_detected(self):
        _, root = self.dense
        values = np.load(root / "teacher_features.npy")
        values[0, 0] = .5
        np.save(root / "teacher_features.npy", values)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            AlignedTeacherCache(root).validate_artifacts()

    def test_valid_norm_invalid_zero_and_finite_checks(self):
        _, root = self.dense
        path = root / "teacher_features.npy"
        original = np.load(path)
        for index, value, message in [(0, .5, "L2 normalized"),
                                      (1, 1., "Invalid teacher rows"),
                                      (0, np.nan, "non-finite")]:
            with self.subTest(index=index, value=value):
                features = original.copy()
                features[index, 0] = value
                np.save(path, features)
                meta_path = root / "metadata.json"
                metadata = json.loads(meta_path.read_text())
                metadata["artifact_sha256"][path.name] = sha256(path)
                meta_path.write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, message):
                    AlignedTeacherCache(root).validate_artifacts()

    def test_mask_count_consistency_and_array_contract(self):
        _, root = self.dense
        path = root / "view_counts.npy"
        counts = np.load(path)
        counts[0] = 0
        np.save(path, counts)
        with self.assertRaisesRegex(ValueError, "view_counts"):
            AlignedTeacherCache(root)
        np.save(path, counts.astype(np.int64))
        with self.assertRaisesRegex(ValueError, "dtype"):
            AlignedTeacherCache(root)

    def test_unchanged_dense_cache_passes_artifact_validation(self):
        room, root = self.dense
        self.assertEqual(AlignedTeacherCache(root, room).validate_artifacts(), 0.)


if __name__ == "__main__":
    unittest.main()
