from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from ditr_dgcnn.finetuning_data import TrainingBlocks, build_geometry, load_release
from ditr_dgcnn.geometry import NormalSettings, estimate_normals
from ditr_dgcnn.paired_finetuning_smoke import _fixture
from ditr_dgcnn.paired_run_state import read_snapshot
from ditr_dgcnn.score_paired_finetuning import SemanticFragments, room_sample, score_rooms, sealed_models
from ditr_dgcnn.splits import room_hash
from ditr_dgcnn.surface_normal_finetuning import FORMAT, FineTuningModel, Settings, losses, run_pair


def settings():
    return Settings.parse(dict(seed=0, epochs=2, checkpoint_rule='fixed_last', samples_per_room=2, batch_size=2,
                               points_per_block=32, block_size_m=1.5, voxel_size_m=.02, learning_rate=1e-4,
                               min_learning_rate=1e-5, weight_decay=1e-4, dropout=.5, normal_loss_weight=.2,
                               normal_head_widths=[], normal_settings=asdict(NormalSettings())))


def _tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_tree_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def test_resume_inside_normals_arm_matches_uninterrupted_run(tmp_path):
    torch.set_num_threads(1)
    release, fitting, device = load_release(), settings(), torch.device('cpu')
    source = tmp_path / 'source'
    geometry = tmp_path / 'geometry'
    records = _fixture(tmp_path)
    build_geometry(source, geometry, records, fitting.normal_settings)
    blocks = TrainingBlocks(source, geometry, records, fitting)
    digest = sha256(json.dumps(asdict(fitting), sort_keys=True).encode()).hexdigest()

    def run(out, **kwargs):
        return run_pair(release, blocks, fitting, digest, device, out,
                        fixture_probe=lambda *unused: None, **kwargs)

    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    a = run(full)
    pause = run(resumed, stop_after_updates=5)
    assert pause['status'] == 'paused' and pause['arm'] == 'normals'
    assert not (resumed / 'receipt.json').exists()
    pointer = json.loads((resumed / 'normals/state.json').read_text())
    assert (pointer['epoch'], pointer['next_sample'], pointer['updates']) == (0, 2, 1)
    b = run(resumed, resume=True)
    assert a['lineage'] == b['lineage']
    for arm in ('baseline', 'normals'):
        for file in ['model_last.pth']:
            left = torch.load(full / arm / file, weights_only=True)
            right = torch.load(resumed / arm / file, weights_only=True)
            assert _tree_equal(left, right)
        left, _ = read_snapshot(full / arm, arm, a['lineage'])
        right, _ = read_snapshot(resumed / arm, arm, b['lineage'])
        assert _tree_equal(left['optimizer'], right['optimizer'])
        assert _tree_equal(left['scheduler'], right['scheduler'])
        for history in (left['progress']['history'], right['progress']['history']):
            for row in history:
                del row['seconds']
        assert _tree_equal(left['progress'], right['progress'])
    receipt = resumed / 'receipt.json'
    with pytest.raises(ValueError, match='completed released-training pair'):
        sealed_models(receipt, sha256(receipt.read_bytes()).hexdigest(), release, device)
    path = resumed / 'normals' / f"resume-{json.loads((resumed / 'normals/state.json').read_text())['slot']}.pth"
    with path.open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='digest differs'):
        read_snapshot(resumed / 'normals', 'normals', b['lineage'])


def test_exact_pca_partial_queries_and_full_room_scoring(tmp_path):
    from ditr_dgcnn.finetuning_data import read_training_room

    records = _fixture(tmp_path)
    rooms = [(room, read_training_room(tmp_path / 'source', room, records)) for room in records]
    sample = rooms[0][1]
    pick = np.array([12, 1, 48, 12])
    full = estimate_normals(sample.xyz)
    subset = estimate_normals(sample.xyz, query_ids=pick)
    for exact, queries in zip(full, subset):
        np.testing.assert_array_equal(exact[pick], queries)

    model = SemanticFragments(FineTuningModel(.5).eval())
    result = score_rooms(dict(baseline=model, normals=deepcopy(model)), rooms, settings())
    assert result['delta_miou_pp'] == 0
    assert result['arms']['baseline']['evaluated_points'] == 98
    sample = room_sample(sample, rooms[0][0], settings())
    frags = list(sample['fragment_list'])
    assert max(len(f['point_ids']) for f in frags) == 32
    assert min(len(f['point_ids']) for f in frags) < 20
    from ditr_dgcnn.evaluation import infer_room
    with pytest.raises(ValueError, match='overlap'):
        infer_room(model, dict(sample, fragment_list=[*frags, frags[0]]))
    with pytest.raises(ValueError, match='Incomplete'):
        infer_room(model, dict(sample, fragment_list=frags[:-1]))


def test_cross_entropy_value_and_gradient_match_standard_loss():
    x = torch.randn(2, 13, 19, requires_grad=True)
    y = torch.randint(0, 13, (2, 19))
    actual = losses({'segmentation': x}, y, None, None, 0)[0]
    expected = torch.nn.functional.cross_entropy(x, y)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])


def test_sealed_models_match_arm_checkpoint_and_receipt(tmp_path):
    release, fitting = load_release(), settings()
    lineage = dict(scope='released_training', release=release.identity, training_rooms=51,
                   training_room_sha256=room_hash(release.train_records))
    history = [dict(epoch=epoch, sample_ids_sha256='a' * 64, updates=51, point_rows=3264) for epoch in (1, 2)]
    receipt = dict(status='complete', checkpoint_rule='fixed_last', paired_point_ids=True, area5_access=False,
                   settings=asdict(fitting), lineage=lineage, arms={})
    for arm in ('baseline', 'normals'):
        model = FineTuningModel(fitting.dropout, fitting.normal_head_widths if arm == 'normals' else None)
        state = model.state_dict()
        checkpoint = tmp_path / arm / 'model_last.pth'
        checkpoint.parent.mkdir()
        torch.save(dict(format=FORMAT, arm=arm, epoch=2, checkpoint_rule='fixed_last', settings=asdict(fitting),
                        model=state, lineage=lineage), checkpoint)
        receipt['arms'][arm] = dict(epoch=2, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                                    history=history, semantic_reload_verified=True,
                                    removed_normal_head_keys=sorted(k for k in state if k.startswith('normal_head.')))
    path = tmp_path / 'receipt.json'
    path.write_text(json.dumps(receipt))
    models, resolved, _ = sealed_models(path, sha256(path.read_bytes()).hexdigest(), release, 'cpu')
    assert resolved == fitting and set(models) == {'baseline', 'normals'}
    receipt['arms']['normals']['checkpoint_sha256'] = receipt['arms']['baseline']['checkpoint_sha256']
    (tmp_path / 'normals/model_last.pth').write_bytes((tmp_path / 'baseline/model_last.pth').read_bytes())
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='sealed pair identity'):
        sealed_models(path, sha256(path.read_bytes()).hexdigest(), release, 'cpu')
