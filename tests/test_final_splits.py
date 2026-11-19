"""Final conditions consume the common main protocol, never a private subset."""
import copy
import json
from pathlib import Path
import pytest
from test_cached_ditr_protocol import assets, scoped_index
from ditr_dgcnn.protocol import create_protocol, sha256
from ditr_dgcnn.splits import load_split, select_labeled_rooms
from ditr_dgcnn.final_config import load_study, resolve, preflight, contract, split_path


@pytest.fixture(params=['all', 'train'])
def common(assets, tmp_path, request):
    source, index = assets.source, assets.index
    if request.param == 'train':
        index = tmp_path / 'train-area-index.json'
        index.write_text(json.dumps(scoped_index(assets, [1, 2, 3, 4, 6])))
    manifests = {}
    for budget in (25, 100):
        path = tmp_path / f'area5-label{budget}-subset0.json'
        create_protocol(source, index, label_percent=budget, subset_seed=0, output=path)
        manifests[budget] = path
    return source, index, manifests


def test_all_conditions_share_main_membership(common):
    source, index, manifests = common
    study = load_study()
    for budget, path in manifests.items():
        expected = load_split(path)
        for condition in study['conditions']:
            for seed in study['seeds']:
                cfg = resolve(study, condition, seed, budget, 'dgcnn', 'supervised',
                              dict(source_root=str(source), trusted_split_sha256=sha256(path)), path)
                for key in ('train_pool', 'labeled_train', 'distill_train', 'val', 'test'):
                    assert cfg['split'][key] == expected[key]
                assert cfg['split']['protocol']['name'] == 's3dis-area-holdout'
                assert preflight(cfg)['errors'] == []
        assert expected['labeled_train'] == select_labeled_rooms(expected['train_pool'], budget, 0)
        assert len(expected['train_pool']) == 204 and len(expected['test']) == 68
        assert len(expected['labeled_train']) == (51 if budget == 25 else 204)
        assert 'Area_3/hallway_5' not in expected['distill_train']
        assert 'Area_3/hallway_5' in expected['train_pool']


def test_common_manifest_required_by_default(common, monkeypatch):
    _, _, manifests = common
    monkeypatch.delenv('S3DIS_SPLIT', raising=False)
    with pytest.raises(ValueError, match='common manifest'):
        split_path(25)
    monkeypatch.setenv('S3DIS_SPLIT', str(manifests[25]))
    cfg = resolve(load_study(), 'scratch', 0, 25, 'dgcnn', 'supervised', {})
    assert cfg['split_path'] == str(manifests[25])
    with pytest.raises(ValueError, match='label budget/seed'):
        resolve(load_study(), 'scratch', 0, 100, 'dgcnn', 'supervised', {})


def test_common_source_seal_checked_before_training(common):
    source, _, manifests = common
    cfg = resolve(load_study(), 'scratch', 0, 25, 'dgcnn', 'supervised',
                  dict(source_root=str(source)), manifests[25])
    room = cfg['split']['labeled_train'][0]
    path = source / room / 'metadata.json'
    before = path.read_bytes()
    try:
        path.write_bytes(before + b'\n')
        assert f'Source differs from common split: {room}' in preflight(cfg)['errors']
    finally:
        path.write_bytes(before)


def test_main_manifest_mutations_rejected(common, tmp_path):
    _, _, manifests = common
    original = json.loads(manifests[25].read_text())
    for mutate in ('label', 'test', 'exclusion', 'source'):
        data = copy.deepcopy(original)
        if mutate == 'label': data['labeled_train'].pop()
        if mutate == 'test': data['test'].pop()
        if mutate == 'exclusion': data['distill_exclusions'] = []
        if mutate == 'source': data['source_rooms'][data['train_pool'][0]]['num_points'] += 1
        path = tmp_path / 'bad.json'; path.write_text(json.dumps(data))
        with pytest.raises(ValueError): load_split(path)
