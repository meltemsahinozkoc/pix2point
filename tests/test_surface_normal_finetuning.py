from dataclasses import asdict
from hashlib import sha256
import json

import pytest
import torch

from ditr_dgcnn.finetuning_data import load_release, training_path
from ditr_dgcnn.surface_normal_finetuning import FineTuningModel, FORMAT, Settings, approved_settings, load_semantic
from ditr_dgcnn.geometry import NormalSettings


def fixture_settings():
    return dict(seed=0, epochs=1, checkpoint_rule='fixed_last', samples_per_room=1, batch_size=2,
                points_per_block=20, block_size_m=1.5, voxel_size_m=0., learning_rate=1e-4,
                min_learning_rate=0., weight_decay=0., dropout=.5, normal_loss_weight=.2,
                normal_head_widths=[8], normal_settings=asdict(NormalSettings()))


def test_untrusted_settings_and_selection_are_rejected(tmp_path):
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps(fixture_settings()))
    with pytest.raises(ValueError, match='independently approved'):
        approved_settings(path, '0' * 64)
    assert approved_settings(path, sha256(path.read_bytes()).hexdigest()).epochs == 1
    with pytest.raises(ValueError, match='fixed-last'):
        Settings.parse(dict(fixture_settings(), checkpoint_rule='best_area5'))


def test_training_paths_reject_heldout_and_symlinks(tmp_path):
    train, heldout = 'Area_1/office_1', 'Area_5/office_1'
    (tmp_path / heldout).mkdir(parents=True)
    (tmp_path / train).parent.mkdir()
    (tmp_path / train).symlink_to(tmp_path / heldout)
    with pytest.raises(ValueError, match='outside the released labeled training set'):
        training_path(tmp_path, heldout, {heldout: {}})
    with pytest.raises(ValueError, match='must be local'):
        training_path(tmp_path, train, {train: {}})


def test_unpinned_bundle_is_rejected(tmp_path):
    path = tmp_path / 'bundle.zip'
    path.write_bytes(b'untrusted')
    with pytest.raises(ValueError, match='pinned artifact'):
        load_release(path)


def test_fixed_last_reload_strips_only_declared_normal_keys(tmp_path):
    settings = fixture_settings()
    model = FineTuningModel(settings['dropout'], settings['normal_head_widths'])
    checkpoint = tmp_path / 'last.pth'
    payload = dict(format=FORMAT, arm='normals', epoch=1, checkpoint_rule='fixed_last',
                   settings=settings, model=dict(model.state_dict()))

    def load():
        torch.save(payload, checkpoint)
        return load_semantic(checkpoint, sha256(checkpoint.read_bytes()).hexdigest())

    semantic, removed = load()
    assert removed == ['normal_head.0.bias', 'normal_head.0.weight', 'normal_head.2.bias', 'normal_head.2.weight']
    assert set(semantic.state_dict()) == set(payload['model']) - set(removed)
    assert all(torch.equal(value, payload['model'][key]) for key, value in semantic.state_dict().items())
    with torch.inference_mode():
        assert semantic(torch.zeros(1, 6, 3))['segmentation'].shape == (1, 13, 3)
    payload['epoch'] = 2
    with pytest.raises(ValueError, match='scheduled last epoch'):
        load()
    payload['epoch'] = 1
    payload['model']['normal_head.99.weight'] = torch.ones(3)
    with pytest.raises(ValueError, match='keys or tensor layout'):
        load()
