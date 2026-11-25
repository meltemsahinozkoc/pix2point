from dataclasses import asdict
from hashlib import sha256
import json

import pytest
import torch

from ditr_dgcnn import finetuning_queue as queue
from ditr_dgcnn.finetuning_data import TrainingBlocks, build_geometry, load_release, read_training_room
from ditr_dgcnn.matched_scratch import scratch_lineage, verified_scratch
from ditr_dgcnn.paired_finetuning_smoke import _fixture
from ditr_dgcnn.paired_run_state import read_snapshot, write_json
from ditr_dgcnn.score_paired_finetuning import SemanticFragments, main as primary_score, score_rooms
from ditr_dgcnn.splits import room_hash
from ditr_dgcnn.surface_normal_finetuning import FORMAT, FineTuningModel, load_semantic
from test_paired_finetuning_execution import _tree_equal, settings


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_queue_stops_on_failure_and_resumes_both_phases(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    fitting, release = settings(), load_release()
    source, geometry = tmp_path / 'source', tmp_path / 'geometry'
    records = _fixture(tmp_path)
    build_geometry(source, geometry, records, fitting.normal_settings)
    blocks = TrainingBlocks(source, geometry, records, fitting)
    settings_sha = sha256(json.dumps(asdict(fitting), sort_keys=True).encode()).hexdigest()

    def run(output, **arguments):
        return queue.train_queue(release, blocks, fitting, settings_sha, 'cpu', output,
                                 fixture_probe=lambda *unused: None, **arguments)

    uninterrupted, restarted = tmp_path / 'full', tmp_path / 'restarted'
    run(uninterrupted)
    assert run(restarted, stop=5) == dict(status='paused', phase='normals')
    assert not (restarted / 'scratch').exists()
    assert not (restarted / 'queue-receipt.json').exists()

    def fail(*args, **kw):
        raise RuntimeError('Fixture stops on scratch start')

    with monkeypatch.context() as patch:
        patch.setattr(queue, 'run_scratch', fail)
        with pytest.raises(RuntimeError, match='Fixture stops'):
            run(restarted, resume=True)
    assert json.loads((restarted / 'queue-state.json').read_text())['status'] == 'failed'
    assert not (restarted / 'queue-receipt.json').exists()
    pair_path = restarted / 'paired/receipt.json'
    pair_digest = digest(pair_path)
    pair = json.loads(pair_path.read_bytes())
    with pytest.raises(ValueError, match='Use the queue scorer'):
        primary_score(['--paired-receipt', str(pair_path), '--approved-receipt-sha256', pair_digest,
                       '--prepared-area5', str(tmp_path / 'unused'), '--device', 'cpu',
                       '--output', str(tmp_path / 'legacy-scores.json'), '--confirm-area5'])
    assert run(restarted, resume=True, stop=1) == dict(status='paused', phase='scratch')
    assert not (restarted / 'queue-receipt.json').exists()
    pointer = json.loads((restarted / 'scratch/state.json').read_text())
    assert (pointer['epoch'], pointer['next_sample'], pointer['updates']) == (0, 2, 1)
    seal = run(restarted, resume=True)
    assert seal['order'] == ['baseline', 'normals', 'scratch']
    assert seal['paired_receipt_sha256'] == pair_digest == digest(pair_path)
    assert seal['scratch_receipt_sha256'] == digest(restarted / 'scratch/receipt.json')
    assert seal['queue_receipt_sha256'] == digest(restarted / 'queue-receipt.json')
    assert json.loads((restarted / 'queue-state.json').read_text())['status'] == 'complete'
    full_scratch, resumed_scratch = (
        torch.load(out / 'scratch/model_last.pth', weights_only=True) for out in (uninterrupted, restarted))
    assert _tree_equal(full_scratch['model'], resumed_scratch['model'])
    left, right = [read_snapshot(out / 'scratch', 'scratch', payload['lineage'])[0]
                   for out, payload in ((uninterrupted, full_scratch), (restarted, resumed_scratch))]
    for key in ('optimizer', 'scheduler', 'rng'):
        assert _tree_equal(left[key], right[key])

    models = {}
    for arm, row in pair['arms'].items():
        model, _ = load_semantic(restarted / 'paired' / arm / 'model_last.pth', row['checkpoint_sha256'])
        models[arm] = SemanticFragments(model)
    scratch, scratch_receipt = verified_scratch(restarted / 'scratch', pair, pair_digest, fitting)
    assert scratch_receipt['lineage']['initialization'] == 'seeded_random_encoder'
    models['scratch'] = SemanticFragments(scratch)
    rooms = [(room, read_training_room(source, room, records)) for room in records]
    scores = score_rooms(models, rooms, fitting)
    assert set(scores['arms']) == {'baseline', 'normals', 'scratch'}
    assert {row['evaluated_points'] for row in scores['arms'].values()} == {98}
    monkeypatch.setattr(queue, 'read_heldout_room', lambda *args: pytest.fail('No holdout room may be opened'))
    with pytest.raises(ValueError, match='all three fixed checkpoints from released training'):
        queue.main(['score', '--queue', str(restarted), '--approved-receipt-sha256', seal['queue_receipt_sha256'],
                    '--prepared-area5', str(tmp_path / 'unused'), '--output', str(tmp_path / 'scores.json'),
                    '--device', 'cpu', '--confirm-area5'])


def test_sealed_queue_checks_all_checkpoints_before_loading_rooms(tmp_path, monkeypatch):
    release, fitting = load_release(), settings()
    lineage = dict(scope='released_training', release=release.identity, training_rooms=51,
                   training_room_sha256=room_hash(release.train_records))
    history = [dict(epoch=epoch, sample_ids_sha256='a' * 64, updates=51, point_rows=3264,
                    learning_rate=.001, normal_loss=None, valid_normal_rows=0) for epoch in (1, 2)]
    pair = dict(status='complete', checkpoint_rule='fixed_last', paired_point_ids=True, area5_access=False,
                settings=asdict(fitting), lineage=lineage, arms={})

    def checkpoint(directory, arm, contract):
        directory.mkdir(parents=True)
        head = fitting.normal_head_widths if arm == 'normals' else None
        state = FineTuningModel(fitting.dropout, head).state_dict()
        path = directory / 'model_last.pth'
        torch.save(dict(format=FORMAT, arm=arm, epoch=2, checkpoint_rule='fixed_last', model=state,
                        settings=asdict(fitting), lineage=contract), path)
        return dict(epoch=2, checkpoint_sha256=digest(path), history=history, semantic_reload_verified=True)

    pair_root = tmp_path / 'paired'
    for arm in ('baseline', 'normals'):
        row = checkpoint(pair_root / arm, arm, lineage)
        row['removed_normal_head_keys'] = ['normal_head.0.bias', 'normal_head.0.weight'] if arm == 'normals' else []
        pair['arms'][arm] = row
    pair_path = pair_root / 'receipt.json'
    write_json(pair_path, pair)
    pair_sha = digest(pair_path)
    scratch_root = tmp_path / 'scratch'
    scratch_contract = scratch_lineage(pair, pair_sha)
    row = checkpoint(scratch_root, 'scratch', scratch_contract)
    write_json(scratch_root / 'receipt.json', dict(row, status='complete', arm='scratch', lineage=scratch_contract))
    seal = tmp_path / 'queue-receipt.json'
    checkpoints = {arm: row['checkpoint_sha256'] for arm, row in pair['arms'].items()}
    checkpoints['scratch'] = row['checkpoint_sha256']
    write_json(seal, dict(status='complete', scope='released_training', area5_access=False,
                          order=['baseline', 'normals', 'scratch'], paired_receipt_sha256=pair_sha,
                          scratch_receipt_sha256=digest(scratch_root / 'receipt.json'), checkpoints=checkpoints))

    models, loaded, _ = queue.sealed_queue(tmp_path, digest(seal), release, 'cpu')
    assert loaded == fitting and set(models) == {'baseline', 'normals', 'scratch'}
    with (scratch_root / 'model_last.pth').open('ab') as output:
        output.write(b'changed')
    monkeypatch.setattr(queue, 'read_heldout_room', lambda *args: pytest.fail('No holdout room may be opened'))
    with pytest.raises(ValueError, match='Scratch checkpoint digest differs'):
        queue.main(['score', '--queue', str(tmp_path), '--approved-receipt-sha256', digest(seal),
                    '--prepared-area5', str(tmp_path / 'unused'), '--output', str(tmp_path / 'scores.json'),
                    '--device', 'cpu', '--confirm-area5'])
