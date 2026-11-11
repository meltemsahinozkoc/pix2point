"""Whole-dataset tests use tiny synthetic rooms, never claim full real validation."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from ditr_dgcnn.splits import S3DIS_ROOMS
from aligned_data.__main__ import main
from aligned_data.config import sha256
from aligned_data.full import cache_all, inventory_raw, inventory_registered, prepare_all, annotation_source, _validate_existing
from aligned_data.registered import AREA_MAPPING


def snapshot(root):
    return {p.relative_to(root).as_posix():(sha256(p),p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


class FullTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='aligned-full-')
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.raw, self.registered = self.base/'raw', self.base/'registered'
        self.sources, self.output, self.hub = self.base/'source arrays', self.base/'teacher', self.base/'hub'
        for room in S3DIS_ROOMS:
            annotation = self.raw/room/'Annotations/ceiling_1.txt'
            annotation.parent.mkdir(parents=True)
            annotation.write_text('0 0 1 50 30 10\n')
        for names in AREA_MAPPING.values():
            for name in names:
                root = self.registered/name
                for domain in ('rgb','depth','pose'):
                    (root/'data'/domain).mkdir(parents=True)
                stem='camera_test_office_1_frame_000_domain_'
                Image.new('RGB',(8,8),(50,30,10)).save(root/'data/rgb'/f'{stem}rgb.png')
                Image.fromarray(np.full((8,8),512,np.uint16)).save(root/'data/depth'/f'{stem}depth.png')
                (root/'data/pose'/f'{stem}pose.json').write_text(json.dumps(dict(
                    camera_rt_matrix=np.eye(4)[:3].tolist(),camera_k_matrix=np.eye(3).tolist())))
        for name,replacement in (
            ('load_teacher',lambda config:object()),
            ('teacher_metadata',lambda model,config:dict(requires_grad=False,eval_mode=True)),
            ('extract_map',lambda model,path,config:(torch.ones(1,384,37,37),(8,8)))):
            mocked=patch('aligned_data.pipeline.'+name,replacement)
            mocked.start()
            self.addCleanup(mocked.stop)

    def generate(self, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            return cache_all(self.raw,self.registered,self.sources,self.output,self.hub,device='cpu', **options)

    def test_complete_inventory_index_and_read_only_repeat(self):
        raw_before=snapshot(self.raw)
        prepared=prepare_all(self.raw,self.sources)
        self.assertEqual(prepared['num_rooms'],272)
        sources_before=snapshot(self.sources)
        observed=inventory_registered(self.registered)
        self.assertEqual(len(observed['subtrees']),7)
        self.assertEqual(observed['rooms']['Area_5/office_1'],2)
        self.assertEqual(sum(observed['rooms'].values()),7)
        self.assertIn('wholly_missing_triplets_not_provable',observed['inventory_scope'])
        result=self.generate()
        self.assertEqual(result['summary']['num_rooms'],272)
        self.assertNotIn('requested_areas', result)
        self.assertNotIn('not_requested_rooms', result['summary'])
        self.assertEqual(result['summary']['verified_rooms'],6)
        self.assertEqual(result['summary']['no_registered_views'],266)
        self.assertEqual(result['summary']['num_views'],7)
        self.assertEqual({r['room_id'] for r in result['rooms']},set(S3DIS_ROOMS))
        for row in result['rooms']:
            if row['status']=='NO_REGISTERED_VIEWS':
                self.assertEqual(row['num_views'],0)
                self.assertTrue(row['reason'])
                self.assertFalse((self.output/row['room_id']).exists())
        first=snapshot(self.output)
        self.assertEqual(self.generate(),result)
        self.assertEqual(snapshot(self.output),first)
        self.assertEqual(snapshot(self.sources),sources_before)
        self.assertEqual(snapshot(self.raw),raw_before)
        self.assertEqual(json.loads((self.output/'index.json').read_text()),result)

    def test_selected_areas_keep_complete_index_and_preserve_unrequested_rooms(self):
        prepare_all(self.raw, self.sources)
        areas = [1, 2, 3, 4, 6]
        with patch('aligned_data.full.annotation_source', wraps=annotation_source) as raw_checks, \
                patch('aligned_data.full._validate_existing', wraps=_validate_existing) as array_checks:
            result = self.generate(areas=areas)
        self.assertEqual(result['requested_areas'], areas)
        self.assertEqual(result['summary']['num_rooms'], 272)
        self.assertEqual(result['summary']['not_requested_rooms'], 68)
        self.assertEqual(result['summary']['verified_rooms'], 5)
        self.assertTrue(all(not call.args[1].startswith('Area_5/') for call in raw_checks.call_args_list))
        self.assertTrue(all(call.args[0].parent.name != 'Area_5' for call in array_checks.call_args_list))
        heldout = [row for row in result['rooms'] if row['room_id'].startswith('Area_5/')]
        for row in heldout:
            self.assertEqual(row['status'], 'NOT_REQUESTED')
            self.assertNotIn('root', row)
            self.assertNotIn('metadata_sha256', row)
            self.assertFalse((self.output / row['room_id']).exists())
        self.assertEqual(next(row for row in heldout if row['room_id'] == 'Area_5/office_1')['num_views'], 2)
        before = snapshot(self.output)
        self.assertEqual(self.generate(areas=list(reversed(areas))), result)
        self.assertEqual(snapshot(self.output), before)
        with self.assertRaisesRegex(ValueError, 'different Areas'):
            self.generate()
        self.assertEqual(snapshot(self.output), before)

    def test_unrequested_source_arrays_still_must_exist(self):
        prepare_all(self.raw, self.sources)
        (self.sources / 'Area_5/office_1/xyz.npy').unlink()
        with self.assertRaises(FileNotFoundError):
            self.generate(areas=[1, 2, 3, 4, 6])
        self.assertFalse(self.output.exists())

    def test_invalid_areas_fail_before_inventory_or_outputs(self):
        for areas in ([], [0], [7], [True], [1, 1], ['1'], '1,2'):
            with self.subTest(areas=areas), patch('aligned_data.full.inventory_raw') as inventory:
                with self.assertRaisesRegex(ValueError, 'areas'):
                    self.generate(areas=areas)
                inventory.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_missing_raw_room_and_unexpected_room_fail_before_writes(self):
        room=self.raw/S3DIS_ROOMS[-1]
        room.rename(room.with_name('unexpected_999'))
        with self.assertRaises(ValueError):
            prepare_all(self.raw,self.sources)
        self.assertFalse(self.sources.exists())

    def test_missing_subtree_fails_before_output_or_source_mutation(self):
        prepare_all(self.raw,self.sources)
        before=snapshot(self.sources)
        shutil.rmtree(self.registered/'area_5b')
        with self.assertRaises(FileNotFoundError):
            self.generate()
        self.assertFalse(self.output.exists())
        self.assertEqual(snapshot(self.sources),before)

    def test_unpaired_views_fail_before_outputs(self):
        extra=self.registered/'area_6/data/depth/camera_test_office_1_frame_001_domain_depth.png'
        extra.write_bytes(b'extra unpaired depth')
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            self.generate()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sources.exists())

    def test_missing_prepared_sources_are_not_created_by_cache_all(self):
        with self.assertRaisesRegex(FileNotFoundError,'run prepare-all'):
            self.generate()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sources.exists())

    def test_corrupted_source_cache_is_read_only_and_no_index_is_created(self):
        prepare_all(self.raw,self.sources)
        corrupt=self.sources/S3DIS_ROOMS[-1]/'rgb.npy'
        corrupt.write_bytes(b'corruption')
        before=snapshot(self.sources)
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            self.generate()
        self.assertFalse(self.output.exists())
        self.assertEqual(snapshot(self.sources),before)

    def test_generation_failure_does_not_publish_index(self):
        prepare_all(self.raw,self.sources)
        with patch('aligned_data.pipeline.build',side_effect=RuntimeError('synthetic failure')):
            with self.assertRaisesRegex(RuntimeError,'synthetic failure'):
                self.generate()
        self.assertFalse((self.output/'index.json').exists())

    def test_geometry_device_reaches_room_builder_without_changing_teacher_device(self):
        prepare_all(self.raw, self.sources)
        with patch('torch.cuda.is_available', return_value=True), \
                patch('torch.cuda.device_count', return_value=2), \
                patch('aligned_data.pipeline.build', side_effect=RuntimeError('stop before teacher')) as build:
            with self.assertRaisesRegex(RuntimeError, 'stop before teacher'):
                cache_all(self.raw, self.registered, self.sources, self.output, self.hub,
                          device='cpu', geometry_device='cuda:1', teacher_batch_size=4, aggregation_device='auto')
        config = build.call_args.args[0]
        self.assertEqual(config['geometry_device'], 'cuda:1')
        self.assertEqual(config['device'], 'cpu')
        self.assertEqual(config['teacher_batch_size'], 4)
        self.assertEqual(config['aggregation_device'], 'auto')

    def test_roots_cannot_overlap(self):
        with self.assertRaisesRegex(ValueError,'separate'):
            prepare_all(self.raw,self.raw/'derived')
        self.assertFalse((self.raw/'derived').exists())
        with self.assertRaisesRegex(ValueError,'separate'):
            cache_all(self.raw,self.registered,self.sources,self.raw,self.hub,device='cpu')

    def test_torch_hub_inside_inputs_fails_before_any_writes(self):
        before = snapshot(self.base)
        for root in (self.raw, self.registered, self.sources):
            hub = root / 'hub'
            with self.subTest(root=root), patch('aligned_data.pipeline.build') as build:
                with self.assertRaisesRegex(ValueError, 'separate'):
                    cache_all(self.raw, self.registered, self.sources,
                              self.output, hub, device='cpu')
                build.assert_not_called()
                self.assertFalse(hub.exists())
                self.assertFalse(self.output.exists())
                self.assertEqual(snapshot(self.base), before)

    def test_nested_legacy_source_layout_is_reused_without_direct_duplicates(self):
        (self.sources/'rooms').mkdir(parents=True)
        prepared=prepare_all(self.raw,self.sources)
        self.assertTrue(all('/rooms/Area_' in r['room_cache'] for r in prepared['rooms']))
        self.assertFalse((self.sources/'Area_1').exists())
        result=self.generate()
        self.assertTrue(all('/rooms/Area_' in r['room_cache'] for r in result['rooms']))
        self.assertFalse((self.sources/'Area_1').exists())

    def test_cli_forwards_explicit_roots_and_device(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with patch('aligned_data.full.prepare_all',return_value={}) as prepare:
                main(['prepare-all','--raw-root',str(self.raw),'--room-cache-root',str(self.sources)])
                prepare.assert_called_once_with(str(self.raw),str(self.sources))
            with patch('aligned_data.full.cache_all',return_value={}) as cache:
                main(['cache-all','--raw-root',str(self.raw),'--registered-root',str(self.registered),
                      '--room-cache-root',str(self.sources),'--output-root',str(self.output),
                      '--torch-hub',str(self.hub),'--device','cpu'])
                cache.assert_called_once_with(str(self.raw),str(self.registered),str(self.sources),
                                              str(self.output),str(self.hub),device='cpu', geometry_device='cpu',
                                              teacher_batch_size=1, aggregation_device='cpu', areas=None)


if __name__=='__main__':
    unittest.main()
