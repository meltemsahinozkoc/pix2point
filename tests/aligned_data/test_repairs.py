"""Strict release repair guards exercised with small, hash-pinned synthetic inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from aligned_data.repairs import BYTE_REPAIR, DUPLICATE_REPAIR, repair_bytes
from aligned_data.rooms import prepare_room


def digest(data):
    return hashlib.sha256(data).hexdigest()


class RepairTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="aligned-repair-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.raw = self.base / "raw"
        self.original = b"1 2 3 4 5 103.0\x100000\n6 7 8 9 10 11\n"
        self.clean = self.original.replace(b"\x10", b"")
        self.byte_spec = dict(BYTE_REPAIR, original_sha256=digest(self.original),
                              derived_sha256=digest(self.clean), rows=2, line=1,
                              byte_offset=self.original.index(b"\x10"))

    def write(self, relative, data):
        path = self.raw / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_byte_repair_preserves_original_bytes_and_exact_arrays(self):
        path = self.write(self.byte_spec['path'], self.original)
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        target = self.base / 'repaired'
        with patch('aligned_data.repairs.BYTE_REPAIR', self.byte_spec):
            prepare_room(self.raw, 'Area_5/office_19', target, allow_known_repairs=True)
            metadata_bytes = (target / 'metadata.json').read_bytes()
            prepare_room(self.raw, 'Area_5/office_19', target, allow_known_repairs=True)
            self.assertEqual((target / 'metadata.json').read_bytes(), metadata_bytes)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        meta = json.loads(metadata_bytes)
        record = meta['source']['derived_input_repairs'][0]
        self.assertEqual(record['original_sha256'], digest(self.original))
        self.assertEqual(record['derived_sha256'], digest(self.clean))
        self.assertEqual(record['rows'], 2)
        self.write('Area_3/office_1/Annotations/ceiling_1.txt', self.clean)
        clean_target = self.base / 'clean'
        prepare_room(self.raw, 'Area_3/office_1', clean_target)
        for name in ('xyz.npy', 'rgb.npy', 'labels.npy', 'instance.npy'):
            self.assertEqual((target / name).read_bytes(), (clean_target / name).read_bytes())
        np.testing.assert_array_equal(np.load(target / 'rgb.npy'), [[4,5,103],[9,10,11]])

    def test_all_byte_guards_are_required(self):
        self.assertEqual(repair_bytes(self.original, self.byte_spec), self.clean)
        for key, value in [('original_sha256', '0'*64), ('derived_sha256', '0'*64),
                           ('byte_offset', 0), ('line', 2), ('token', 5), ('rows', 3),
                           ('before', b'wrong'), ('after', b'wrong')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                repair_bytes(self.original, dict(self.byte_spec, **{key:value}))

    def test_unknown_corruption_and_default_mode_fail_without_output(self):
        self.write(self.byte_spec['path'], self.original)
        output = self.base / 'cache'
        with self.assertRaises(ValueError):
            prepare_room(self.raw, 'Area_5/office_19', output)
        self.assertFalse(output.exists())
        # Production catalog must not accept the synthetic source hash.
        with self.assertRaisesRegex(ValueError, 'original SHA256'):
            prepare_room(self.raw, 'Area_5/office_19', output, allow_known_repairs=True)
        self.assertFalse(output.exists())
        self.write('Area_3/office_1/Annotations/ceiling_1.txt', self.original)
        with self.assertRaises(ValueError):
            prepare_room(self.raw, 'Area_3/office_1', output, allow_known_repairs=True)
        self.assertFalse(output.exists())

    def test_exact_duplicate_is_preserved_but_included_once(self):
        spec = dict(DUPLICATE_REPAIR, original_sha256=digest(self.clean),
                    derived_sha256=digest(self.clean), rows=2)
        canonical = self.write(spec['canonical_path'], self.clean)
        duplicate = self.write(spec['path'], self.clean)
        before = {p:(p.read_bytes(),p.stat().st_mtime_ns) for p in (canonical, duplicate)}
        target = self.base / 'duplicate'
        with patch('aligned_data.repairs.DUPLICATE_REPAIR', spec):
            prepare_room(self.raw, 'Area_5/office_36', target, allow_known_repairs=True)
        meta = json.loads((target/'metadata.json').read_text())
        self.assertEqual(meta['objects'], ['wall_3'])
        self.assertEqual(meta['num_points'], 2)
        self.assertEqual(meta['source']['derived_input_repairs'][0]['rows'], 2)
        self.assertEqual({p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before}, before)
        duplicate.write_bytes(self.clean + b'1 2 3 4 5 6\n')
        with patch('aligned_data.repairs.DUPLICATE_REPAIR', spec), self.assertRaises(ValueError):
            prepare_room(self.raw, 'Area_5/office_36', self.base/'bad', allow_known_repairs=True)
        self.assertFalse((self.base/'bad').exists())

    def test_other_identical_duplicates_are_not_removed(self):
        for name in ('wall_3.txt', 'wall_3 (1).txt'):
            self.write('Area_3/office_1/Annotations/' + name, self.clean)
        with self.assertRaisesRegex(ValueError, 'Unexpected annotation'):
            prepare_room(self.raw, 'Area_3/office_1', self.base/'bad', allow_known_repairs=True)
        self.assertFalse((self.base/'bad').exists())


if __name__ == '__main__':
    unittest.main()
