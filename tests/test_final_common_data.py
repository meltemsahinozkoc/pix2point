"""Final-study extensions preserve the shared manifest's sealed source identity."""
import copy
import json

import pytest

from ditr_dgcnn.data import CachedS3DISBlocks, S3DISRoomFragments
from test_cached_ditr_protocol import assets, manifests


def test_geometry_only_keeps_common_membership_without_teacher_access(assets, manifests, tmp_path):
    manifest = manifests[5]
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(manifest))
    dataset = CachedS3DISBlocks(
        str(assets.source), manifest['distill_train'], str(split), phase='distill',
        use_teacher=False, teacher_index='/must-not-open', npoints=8,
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
                                phase='distill', use_teacher=False)
    diagnostic = S3DISRoomFragments(str(assets.source), [room], str(split), split='diagnostic')
    for dataset in (geometry, diagnostic):
        with pytest.raises(ValueError, match='Source room differs from the sealed protocol'):
            dataset._get_room(room)
