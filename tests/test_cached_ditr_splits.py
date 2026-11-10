"""Split boundaries are validated even when a caller uses another group."""
import json
from pathlib import Path
import tempfile
import unittest

from ditr_dgcnn.splits import CLASS_NAMES, load_split, select_labeled_rooms


class SplitTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="ditr-split-test-")
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "split.json"
        self.manifest = dict(train_pool=["Area_1/office_1", "Area_3/office_10"],
                             val=["Area_2/office_1"], test=["Area_5/office_1"],
                             class_names=CLASS_NAMES)

    def write(self, value):
        self.path.write_text(json.dumps(value))
        return self.path

    def test_legacy_train_defaults_to_full_distillation_without_class_names(self):
        legacy = dict(train=self.manifest["train_pool"], val=self.manifest["val"])
        actual = load_split(self.write(legacy))
        self.assertEqual(actual, dict(train_pool=legacy["train"], val=legacy["val"],
                                      test=[], distill_train=legacy["train"], labeled_train=legacy["train"]))

    def test_explicit_distillation_subset_preserves_supervised_pool(self):
        manifest = dict(self.manifest, distill_train=["Area_3/office_10"])
        actual = load_split(self.write(manifest), require_class_names=True)
        self.assertEqual(actual["train_pool"], self.manifest["train_pool"])
        self.assertEqual(actual["distill_train"], ["Area_3/office_10"])
        self.assertEqual(actual["test"], ["Area_5/office_1"])

    def test_non_object_and_missing_required_groups_rejected(self):
        for value in ([], None, {key: rooms for key, rooms in self.manifest.items() if key != "train_pool"},
                      {key: rooms for key, rooms in self.manifest.items() if key != "val"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_split(self.write(value))

    def test_all_groups_reject_bad_list_types_and_members(self):
        for field in ("train_pool", "val", "test", "distill_train", "labeled_train"):
            for value in (None, "Area_5/office_1", [None], [["Area_5/office_1"]], [1]):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    load_split(self.write(dict(self.manifest, **{field: value})))
        for field in ("train_pool", "val", "distill_train", "labeled_train"):
            with self.subTest(empty=field), self.assertRaises(ValueError):
                load_split(self.write(dict(self.manifest, **{field: []})))

    def test_unsafe_room_ids_in_unused_test_group_rejected(self):
        for room in ("Area_0/office_1", "Area_7/office_1", "/Area_5/office_1",
                     "Area_5/../office_1", "Area_5/office_1/extra", "Area_5/.."):
            with self.subTest(room=room), self.assertRaisesRegex(ValueError, "explicit"):
                load_split(self.write(dict(self.manifest, test=[room])))

    def test_duplicates_and_heldout_overlap_rejected(self):
        for field in ("train_pool", "val", "test", "distill_train", "labeled_train"):
            room = self.manifest.get(field, self.manifest["train_pool"])[0]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "duplicate"):
                load_split(self.write(dict(self.manifest, **{field: [room, room]})))
        for overrides in (dict(val=self.manifest["train_pool"][:1]),
                          dict(test=self.manifest["train_pool"][:1]),
                          dict(test=self.manifest["val"])):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "overlap"):
                load_split(self.write(dict(self.manifest, **overrides)))

    def test_distillation_cannot_include_a_heldout_room(self):
        with self.assertRaisesRegex(ValueError, "subset"):
            load_split(self.write(dict(self.manifest, distill_train=self.manifest["test"])))

    def test_labeled_subset_cannot_include_a_heldout_room(self):
        with self.assertRaisesRegex(ValueError, "subset"):
            load_split(self.write(dict(self.manifest, labeled_train=self.manifest["test"])))

    def test_label_selection_is_order_independent_and_rounds_up(self):
        rooms = [f"Area_1/office_{i}" for i in range(1, 6)]
        selected = select_labeled_rooms(rooms, 25, 13)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected, select_labeled_rooms(rooms[::-1], 25, 13))
        self.assertEqual(select_labeled_rooms(rooms), sorted(rooms))
        for percent, seed in ((0, 0), (50, 0), (True, 0), (25, -1), (25, True)):
            with self.subTest(percent=percent, seed=seed), self.assertRaises(ValueError):
                select_labeled_rooms(rooms, percent, seed)

    def test_class_order_optional_but_always_checked_when_supplied(self):
        missing = {key: value for key, value in self.manifest.items() if key != "class_names"}
        load_split(self.write(missing))
        with self.assertRaisesRegex(ValueError, "class_names is required"):
            load_split(self.path, require_class_names=True)
        for names in (None, "ceiling", CLASS_NAMES[::-1], CLASS_NAMES[:-1]):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "class order"):
                load_split(self.write(dict(self.manifest, class_names=names)))

    def test_both_train_aliases_must_describe_the_same_room_pool(self):
        manifest = dict(self.manifest, train=self.manifest["train_pool"][::-1])
        self.assertEqual(load_split(self.write(manifest))["train_pool"], self.manifest["train_pool"])
        for value in (None, self.manifest["val"]):
            with self.subTest(train=value), self.assertRaises(ValueError):
                load_split(self.write(dict(self.manifest, train=value)))


if __name__ == "__main__":
    unittest.main()
