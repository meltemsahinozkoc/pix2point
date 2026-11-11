"""Area mapping and raw-coordinate camera correction independent of training."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from aligned_data.geometry import AREA_5B_CORRECTION, project_points, registered_extrinsic
from aligned_data.pipeline import geometry_for, _signature
from aligned_data.config import object_sha256, validate_config
from aligned_data.registered import room_images, subtree_views


def make_view(root, room='office_1', frame=0, *, extrinsic=None):
    stem = f'camera_test_{room}_frame_{frame:03d}_domain_'
    for domain in ('rgb', 'depth', 'pose'):
        (root/'data'/domain).mkdir(parents=True, exist_ok=True)
    rgb = root/'data/rgb'/f'{stem}rgb.png'
    Image.new('RGB', (8,8), (50,30,10)).save(rgb)
    Image.fromarray(np.full((8,8),512,np.uint16)).save(root/'data/depth'/f'{stem}depth.png')
    (root/'data/pose'/f'{stem}pose.json').write_text(json.dumps(dict(
        camera_rt_matrix=(np.eye(4)[:3] if extrinsic is None else extrinsic).tolist(),
        camera_k_matrix=np.eye(3).tolist())))
    return rgb


class RegisteredTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='aligned-registered-')
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def test_area5_unions_subtrees_but_never_neighbor_rooms(self):
        a = make_view(self.base/'area_5a')
        b = make_view(self.base/'area_5b')
        make_view(self.base/'area_5b', 'office_2')
        self.assertEqual(room_images(self.base, 'Area_5/office_1'), [a,b])
        self.assertEqual(room_images(self.base/'area_5a', 'Area_5/office_1'), [a])
        with self.assertRaisesRegex(ValueError, 'area differs'):
            room_images(self.base/'area_5b', 'Area_3/office_1')
        with self.assertRaisesRegex(ValueError, 'unknown room'):
            subtree_views(self.base/'area_5b', expected_rooms={'office_1'})

    def test_area5_room_may_have_views_in_only_one_subtree(self):
        a = make_view(self.base/'area_5a', 'office_1')
        make_view(self.base/'area_5b', 'office_2')
        self.assertEqual(room_images(self.base, 'Area_5/office_1'), [a])

    def test_legacy_area3_leaf_and_parent_select_identical_views(self):
        image = make_view(self.base/'area_3')
        self.assertEqual(room_images(self.base, 'Area_3/office_1'), [image])
        self.assertEqual(room_images(self.base/'area_3', 'Area_3/office_1'), [image])
        custom = make_view(self.base/'custom_leaf')
        self.assertEqual(room_images(self.base/'custom_leaf', 'Area_3/office_1'), [custom])

    def test_gitkeep_is_ignored_but_unknown_view_files_are_rejected(self):
        root = self.base / 'area_3'
        image = make_view(root)
        for domain in ('rgb', 'depth', 'pose'):
            (root / 'data' / domain / '.gitkeep').touch()
        self.assertEqual(subtree_views(root), [image])
        (root / 'data/rgb/not_a_view.png').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'Unexpected registered view'):
            subtree_views(root)

    def test_missing_or_extra_modality_rejected(self):
        image = make_view(self.base/'area_3')
        pose = image.parents[1]/'pose'/image.name.replace('_domain_rgb.png','_domain_pose.json')
        pose.unlink()
        with self.assertRaises(ValueError):
            room_images(self.base/'area_3', 'Area_3/office_1')

    def test_area5b_right_multiplication_and_no_room_alignment(self):
        rt = np.array([[0,-1,0,2],[1,0,0,3],[0,0,1,0],[0,0,0,1]], dtype=float)
        corrected = registered_extrinsic(rt, 'area_5b')
        np.testing.assert_array_equal(corrected, rt @ AREA_5B_CORRECTION)
        self.assertFalse(np.array_equal(corrected, AREA_5B_CORRECTION @ rt))
        np.testing.assert_array_equal(registered_extrinsic(rt, 'area_5a'), rt)
        xyz = np.array([[1,2,1], [2,1,2]], dtype=float)
        projected = project_points(xyz, corrected, np.eye(3))
        expected = (np.c_[xyz,np.ones(2)] @ (rt @ AREA_5B_CORRECTION).T)[:,:3]
        np.testing.assert_allclose(projected['uv'], expected[:,:2]/expected[:,2,None])
        np.testing.assert_allclose(projected['camera_z'], expected[:,2])
        np.testing.assert_array_equal(registered_extrinsic(rt[:3], 'area_5b'), corrected[:3])

    def test_geometry_applies_area5b_once_and_preserves_raw_point_ids(self):
        image = make_view(self.base/'area_5b')
        xyz = np.array([[0,0,1], [100,100,1]], dtype=float)
        before = xyz.copy()
        match, _ = geometry_for(xyz, image, {'depth_scale':512, 'depth_tolerance_m':.2})
        np.testing.assert_array_equal(match['point_ids'], [0])
        np.testing.assert_allclose(match['uv'], [[6.22617759,4.09703582]], atol=1e-6)
        np.testing.assert_array_equal(xyz,before)

    def test_legacy_area3_signature_is_byte_compatible(self):
        config = validate_config(dict(room_id='Area_3/office_1',room_cache=str(self.base/'source'),
            registered_root=str(self.base/'area_3'), output_root=str(self.base/'output'), torch_hub=str(self.base/'hub')))
        keys = ['room_id','room_cache','registered_root','split_path','depth_scale','depth_tolerance_m']
        self.assertEqual(_signature(config), object_sha256({key:config.get(key) for key in keys}))
        config['room_id'] = 'Area_5/office_1'
        self.assertNotEqual(_signature(config), object_sha256({key:config.get(key) for key in keys}))


if __name__ == '__main__':
    unittest.main()
