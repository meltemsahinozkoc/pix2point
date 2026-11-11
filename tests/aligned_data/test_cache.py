import tempfile
import unittest
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np

from aligned_data.cache import AlignedTeacherCache, export_room_targets
from aligned_data.config import sha256, validation_session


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


    def test_sparse_export_schema_hashes_and_overwrite(self):
        dense = self.dense
        tmp_path = self.tmp_path
        room, root = dense
        path = tmp_path / "targets.npz"
        sidecar = export_room_targets(root, room, path)
        with np.load(path, allow_pickle=False) as result:
            np.testing.assert_array_equal(result["point_index"], [0, 2])
            assert result["point_index"].dtype == np.int64
            assert result["features"].dtype == np.float16 and result["features"].shape == (2, 384)
            assert result["n_points"].shape == () and result["n_points"].dtype == np.int64
            assert result["n_points"] == 5
            assert result["area"].item() == "Area_3" and result["room"].item() == "office_10"
            assert result["source"].dtype.kind == "U"
        assert sidecar["output_sha256"] == sha256(path)
        assert json.loads(Path(str(path) + ".json").read_text()) == sidecar
        with self.assertRaises(FileExistsError):
            export_room_targets(root, room, path)


    def test_export_rejects_dense_feature_corruption(self):
        dense = self.dense
        tmp_path = self.tmp_path
        room, root = dense
        values = np.load(root / "teacher_features.npy")
        values[0, 0] = .5
        np.save(root / "teacher_features.npy", values)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            export_room_targets(root, room, tmp_path / "bad.npz")

    def test_unchanged_norm_check_reused_only_inside_one_session(self):
        room, root = self.dense
        with patch("aligned_data.cache.np.linalg.norm", wraps=np.linalg.norm) as norm:
            with validation_session():
                AlignedTeacherCache(root, room).validate_artifacts()
                AlignedTeacherCache(root, room).validate_artifacts()
            self.assertEqual(norm.call_count, 1)
            AlignedTeacherCache(root, room).validate_artifacts()
            self.assertEqual(norm.call_count, 2)

    def test_changed_norm_with_updated_digest_is_not_reused(self):
        room, root = self.dense
        with validation_session():
            AlignedTeacherCache(root, room).validate_artifacts()
            features = np.load(root / "teacher_features.npy")
            features[0, 0] = .5
            np.save(root / "teacher_features.npy", features)
            meta = json.loads((root / "metadata.json").read_text())
            meta["artifact_sha256"]["teacher_features.npy"] = sha256(root / "teacher_features.npy")
            (root / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "not L2 normalized"):
                AlignedTeacherCache(root, room).validate_artifacts()

    def test_changed_mask_and_counts_recheck_invalid_feature_rows(self):
        room, root = self.dense
        with validation_session():
            AlignedTeacherCache(root, room).validate_artifacts()
            meta = json.loads((root / "metadata.json").read_text())
            for name in ("valid_mask.npy", "view_counts.npy"):
                values = np.load(root / name)
                values[0] = 0
                np.save(root / name, values)
                meta["artifact_sha256"][name] = sha256(root / name)
            (root / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Invalid teacher rows"):
                AlignedTeacherCache(root, room).validate_artifacts()

if __name__ == "__main__":
    unittest.main()
