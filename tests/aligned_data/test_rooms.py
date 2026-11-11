"""Raw annotation identity tests; TMPDIR chooses the temporary data location."""
from pathlib import Path
import json
import shutil
import tempfile
import unittest
import numpy as np
from aligned_data.rooms import CLASSES, prepare_room


class RoomTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="aligned-room-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.raw = self.base / "raw"
        self.ann = self.raw / "Area_3/office_1/Annotations"
        self.ann.mkdir(parents=True)
        self.output = self.base / "cache/Area_3/office_1"
        # Create out of order: file index must be numeric, not lexical/creation order.
        self.write("chair_10.txt", [[10,0,1,10,20,30]])
        self.write("chair_2.txt", [[2,0,1,20,30,40], [3,0,1,30,40,50]])
        self.write("floor_1.txt", [[4,0,0,40,50,60]])
        self.write("stairs_1.txt", [[5,0,0,50,60,70]])
        np.savetxt(self.ann.parent / "office_1.txt", [[999,0,0,1,2,3]])

    def write(self, name, rows):
        np.savetxt(self.ann/name, np.asarray(rows), fmt="%.6f")

    def prepare(self):
        return prepare_room(self.raw, "Area_3/office_1", self.output)

    def test_numeric_order_original_rows_offsets_and_dtypes(self):
        self.assertEqual(self.prepare(), self.output)
        xyz = np.load(self.output/"xyz.npy")
        np.testing.assert_array_equal(xyz[:,0], [2,3,10,4,5])
        self.assertEqual(xyz.dtype, np.float64)
        self.assertEqual(np.load(self.output/"rgb.npy").dtype, np.uint8)
        self.assertEqual(np.load(self.output/"labels.npy").dtype, np.int64)
        self.assertEqual(np.load(self.output/"instance.npy").dtype, np.int32)
        np.testing.assert_array_equal(np.load(self.output/"instance.npy"), [0,0,1,2,3])
        np.testing.assert_array_equal(np.load(self.output/"labels.npy"), [CLASSES.index("chair")]*3+[CLASSES.index("floor"),CLASSES.index("clutter")])
        meta=json.loads((self.output/"metadata.json").read_text())
        self.assertEqual(meta["objects"], ["chair_2","chair_10","floor_1","stairs_1"])
        self.assertEqual(meta["annotation_offsets"], [0,2,3,4,5])
        self.assertEqual(meta["remapped"], {"stairs":1})
        self.assertEqual(meta["source"]["room_id"], "Area_3/office_1")
        self.assertEqual(meta["num_points"], 5)
        self.assertEqual(set(meta["cache_sha256"]), {"xyz.npy","rgb.npy","labels.npy","instance.npy"})

    def test_reuses_only_verified_existing_cache(self):
        self.prepare()
        meta_bytes=(self.output/"metadata.json").read_bytes()
        self.assertEqual(self.prepare(),self.output)
        self.assertEqual((self.output/"metadata.json").read_bytes(),meta_bytes)
        np.save(self.output/"xyz.npy", np.ones((5,3),np.float64))
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            self.prepare()

    def test_same_length_source_reorder_is_rejected(self):
        self.prepare()
        self.write("chair_2.txt", [[3,0,1,30,40,50], [2,0,1,20,30,40]])
        with self.assertRaisesRegex(ValueError,"source changed"):
            self.prepare()

    def test_invalid_color_and_nonfinite_xyz_rejected(self):
        for rows in [[[1,0,1,256,0,0]], [[1,0,1,0.5,0,0]], [[np.nan,0,1,0,0,0]]]:
            self.write("chair_2.txt",rows)
            with self.assertRaises(ValueError):
                self.prepare()
            self.assertFalse(self.output.exists())

    def test_unexpected_annotation_file_rejected(self):
        self.write("chair_2 (1).txt",[[1,2,3,4,5,6]])
        with self.assertRaisesRegex(ValueError,"Unexpected annotation"):
            self.prepare()

    def test_all_areas_preserve_arrays_identity_and_verified_reuse(self):
        self.prepare()
        expected = {p.name: p.read_bytes() for p in self.output.glob("*.npy")}
        for area in range(1, 7):
            room_id = f"Area_{area}/office_1"
            annotation_dir = self.raw / room_id / "Annotations"
            if area != 3:
                shutil.copytree(self.ann, annotation_dir)
            output = self.base / "all-area-cache" / room_id
            with self.subTest(area=area):
                self.assertEqual(prepare_room(self.raw, room_id, output), output)
                self.assertEqual({p.name: p.read_bytes() for p in output.glob("*.npy")}, expected)
                metadata_bytes = (output / "metadata.json").read_bytes()
                metadata = json.loads(metadata_bytes)
                self.assertEqual(metadata["source"]["room_id"], room_id)
                self.assertTrue(all(row["path"].startswith(room_id + "/Annotations/")
                                    for row in metadata["source"]["annotation_files"]))
                self.assertEqual(prepare_room(self.raw, room_id, output), output)
                self.assertEqual((output / "metadata.json").read_bytes(), metadata_bytes)
        area5 = self.base / "all-area-cache/Area_5/office_1"
        np.save(area5 / "xyz.npy", np.zeros((5, 3), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            prepare_room(self.raw, "Area_5/office_1", area5)

    def test_invalid_area_and_path_rejected_without_output(self):
        for room in ["Area_0/office_1", "Area_7/office_1", "Area_3/../office_1",
                     "Area_3/office_1/extra", "/Area_5/office_1", "Area_5/office",
                     "Area_5/office_1\\extra", None, 5]:
            with self.subTest(room=room), self.assertRaises(ValueError):
                prepare_room(self.raw, room, self.output)
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
