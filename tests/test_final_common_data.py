"""Final-study extensions preserve the shared manifest's sealed source identity."""
import copy
import json
import os
from pathlib import Path
import shutil

import pytest

from ditr_dgcnn.data import CachedS3DISBlocks, S3DISRoomFragments
from test_cached_ditr_protocol import assets, manifests, scoped_index
from ditr_dgcnn.protocol import create_protocol, sha256
from ditr_dgcnn.final_config import BASE_MAIN_SHA, load_study, plan, resolve, preflight


def test_geometry_only_keeps_common_membership_without_teacher_access(assets, manifests, tmp_path):
    manifest = manifests[5]
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(manifest))
    dataset = CachedS3DISBlocks(
        str(assets.source), manifest['distill_train'], str(split), phase='distill',
        use_teacher=False, teacher_index='/must-not-open', trusted_split_sha256=sha256(split), npoints=8,
        deterministic_epoch=True, drop_pretrain_labels=True)
    assert dataset.room_ids == manifest['distill_train']
    sample = dataset[0]
    assert 'segment' not in sample and 'teacher_features' not in sample
    assert dataset._teachers == {} and dataset._sealed_teacher_index is None
    with pytest.raises(ValueError, match='complete declared split'):
        CachedS3DISBlocks(str(assets.source), manifest['distill_train'][:1], str(split),
                         phase='distill', use_teacher=False)


def test_geometry_only_and_diagnostic_reject_changed_sealed_sources(assets, manifests, tmp_path):
    manifest = copy.deepcopy(manifests[5])
    room = 'Area_1/office_10'
    manifest['source_rooms'][room]['metadata_sha256'] = '0' * 64
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(manifest))
    geometry = CachedS3DISBlocks(str(assets.source), manifest['distill_train'], str(split),
                                phase='distill', use_teacher=False, teacher_index=assets.index)
    diagnostic = S3DISRoomFragments(str(assets.source), [room], str(split), split='diagnostic')
    for dataset in (geometry, diagnostic):
        with pytest.raises(ValueError, match='Source room differs from the sealed protocol'):
            dataset._get_room(room)


@pytest.mark.parametrize('budget', [25, 100])
@pytest.mark.parametrize('use_teacher', [False, True])
def test_final_loader_consumes_main_train_scoped_cache(assets, tmp_path, budget, use_teacher):
    index = tmp_path / 'train-area-index.json'
    index.write_text(json.dumps(scoped_index(assets, [1, 2, 3, 4, 6])))
    split = tmp_path / 'split.json'
    manifest = create_protocol(assets.source, index, label_percent=budget, output=split)
    dataset = CachedS3DISBlocks(
        str(assets.source), manifest['distill_train'], str(split), phase='distill',
        use_teacher=use_teacher, teacher_index=str(index) if use_teacher else '/must-not-open',
        npoints=8, deterministic_epoch=True, drop_pretrain_labels=True, trusted_split_sha256=sha256(split))
    assert dataset.room_ids == manifest['distill_train']
    assert len(dataset.room_ids) == 203
    assert len(manifest['test']) == 68
    assert all(not room.startswith('Area_5/') for room in dataset.room_ids)
    assert manifest['distill_exclusions'] == [
        dict(room_id='Area_3/hallway_5', reason='NO_REGISTERED_VIEWS')]
    sample = dataset[0]
    assert 'segment' not in sample
    assert ('teacher_features' in sample) == use_teacher
    assert ('valid_mask' in sample) == use_teacher
    dataset.set_epoch(1)
    assert dataset._sample_seed(0) != CachedS3DISBlocks(
        str(assets.source), manifest['distill_train'], str(split), phase='distill',
        use_teacher=False, trusted_split_sha256=sha256(split), deterministic_epoch=True)._sample_seed(0)
    if not use_teacher:
        assert dataset._teachers == {} and dataset._sealed_teacher_index is None


def test_final_plan_points_to_integrated_main_preparation():
    jobs = {job['id']: job for job in plan(load_study())}
    assert jobs['source-rooms']['module'] == 'aligned_data'
    assert jobs['source-rooms']['operation'] == 'prepare-all'
    assert jobs['teacher-targets']['module'] == 'aligned_data'
    assert jobs['teacher-targets']['operation'] == 'cache-all'
    for labels in (25, 100):
        split = jobs[f'split-labels{labels}']
        assert (split['module'], split['operation']) == ('ditr_dgcnn.protocol', 'create')
        assert (split['test_area'], split['label_percent'], split['subset_seed']) == (5, labels, 0)
        assert 'teacher-targets' in split['depends']
        for condition in load_study()['conditions']:
            run = jobs[f'dgcnn/{condition}/seed0/labels{labels}']
            assert split['id'] in run['depends']
            if condition != 'scratch':
                pre = jobs[f'dgcnn/{condition}/seed0/pretrain']
                assert pre['id'] in run['depends'] and 'split-labels25' in pre['depends']
    assert 'split-labels25' in jobs['geometry-targets']['depends']
    assert BASE_MAIN_SHA == '9657eefc5915352d5476cdc20ef0ca28a6652594'


def test_scoped_protocol_through_final_preflight_and_teacher_sample(assets, tmp_path):
    value = scoped_index(assets, [1, 2, 3, 4, 6])
    # Complete the synthetic view receipts required by final preflight without
    # changing the shared main test fixture or touching any real data.
    for row in value['rooms']:
        if row['status'] != 'VERIFIED':
            continue
        target = tmp_path / 'teachers' / row['room_id']
        shutil.copytree(row['root'], target)
        (target / 'views.json').write_text('[{"synthetic_view": 0}]')
        metadata_path = target / 'metadata.json'
        metadata = json.loads(metadata_path.read_text())
        metadata['views_sha256'] = sha256(target / 'views.json')
        metadata_path.write_text(json.dumps(metadata))
        verification_path = target / 'verification.json'
        verification = json.loads(verification_path.read_text())
        verification['metadata_sha256'] = sha256(metadata_path)
        verification_path.write_text(json.dumps(verification))
        row.update(root=str(target), metadata_sha256=sha256(metadata_path),
                   verification_sha256=sha256(verification_path))
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(value))
    split = tmp_path / 'split.json'
    manifest = create_protocol(assets.source, index, label_percent=25, output=split)
    cfg = resolve(load_study(), 'dino_only', 0, 25, 'dgcnn', 'pretrain',
                  dict(source_root=str(assets.source), teacher_index=str(index)), split)
    receipt = preflight(cfg, deep=True)
    assert receipt['errors'] == []
    assert receipt['requested_rooms'] == receipt['teacher_rooms'] == 203
    assert cfg['split']['distill_train'] == manifest['distill_train']
    dataset = CachedS3DISBlocks(
        str(assets.source), cfg['split']['distill_train'], str(split),
        teacher_index=str(index), phase='distill', npoints=8,
        deterministic_epoch=True, drop_pretrain_labels=True)
    sample = dataset[0]
    assert sample['teacher_features'].shape == (8, 384)
    assert sample['valid_mask'].all() and 'segment' not in sample
    index.write_text(index.read_text() + '\n')
    assert 'Teacher index differs from common split' in preflight(cfg)['errors']


def test_false_exclusion_blocked_by_canonical_inputs_and_independent_seal(assets, tmp_path):
    path = tmp_path/'split.json'
    manifest = create_protocol(assets.source, assets.index, label_percent=25, output=path)
    trusted = sha256(path)
    room = manifest['distill_train'].pop(0)
    manifest['distill_exclusions'].append(dict(room_id=room, reason='NO_REGISTERED_VIEWS'))
    manifest['distill_exclusions'].sort(key=lambda row: row['room_id'])
    path.write_text(json.dumps(manifest))
    for arm in ('scratch', 'dino_only', 'geometry_only', 'dino_geometry'):
        phase = 'supervised' if arm == 'scratch' else 'pretrain'
        paths = dict(source_root=str(assets.source), teacher_index=str(assets.index))
        cfg = resolve(load_study(), arm, 0, 25, 'dgcnn', phase, paths, path)
        assert 'Manifest differs from canonical source and teacher index' in preflight(cfg)['errors']
        paths.update(trusted_split_sha256=trusted)
        assert 'Manifest differs from independently trusted SHA256' in preflight(cfg)['errors']
    cfg = resolve(load_study(), 'geometry_only', 0, 25, 'dgcnn', 'prepare-geometry',
                  dict(source_root=assets.source, teacher_index=assets.index), path)
    assert 'Manifest differs from canonical source and teacher index' in preflight(cfg)['errors']
    for use_teacher in (False, True):
        with pytest.raises(ValueError, match='membership differs'):
            CachedS3DISBlocks(assets.source, manifest['distill_train'], path, phase='distill',
                              use_teacher=use_teacher, teacher_index=assets.index)
    with pytest.raises(ValueError, match='independently trusted'):
        CachedS3DISBlocks(assets.source, manifest['distill_train'], path, use_teacher=False)


def test_index_relocation_preserves_bytes_or_requires_new_manifest(assets, tmp_path):
    root = tmp_path/'sender'
    root.mkdir()
    index = root/'index.json'
    rows = scoped_index(assets, [1, 2, 3, 4, 6])
    for row in rows['rooms']:
        if row['status'] == 'VERIFIED':
            teacher = root/'teachers'/row['room_id']
            teacher.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(row['root'], teacher, copy_function=os.link)
            row['root'] = str(teacher.relative_to(root))
    index.write_text(json.dumps(rows))
    manifest = create_protocol(assets.source, index, label_percent=25)
    moved = tmp_path/'receiver'
    root.rename(moved)
    assert create_protocol(assets.source, moved/'index.json', label_percent=25) == manifest
    for row in rows['rooms']:
        if row['status'] == 'VERIFIED':
            row['root'] = str(root/row['root'])
    stale = tmp_path/'absolute.json'
    stale.write_text(json.dumps(rows))
    with pytest.raises(FileNotFoundError):
        create_protocol(assets.source, stale, label_percent=25)
    for row in rows['rooms']:
        if row['status'] == 'VERIFIED':
            row['root'] = str(moved/'teachers'/row['room_id'])
    new = tmp_path/'fresh-index.json'
    new.write_text(json.dumps(rows))
    fresh = create_protocol(assets.source, new, label_percent=25)
    assert fresh['protocol']['teacher_index_sha256'] != manifest['protocol']['teacher_index_sha256']
    assert fresh['protocol']['teacher_inventory_sha256'] == manifest['protocol']['teacher_inventory_sha256']
    assert fresh['distill_train'] == manifest['distill_train']
