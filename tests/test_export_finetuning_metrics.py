import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    'export_finetuning_metrics', Path(__file__).resolve().parents[1] / 'scripts/export_finetuning_metrics.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')
    return exporter.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sealed_snapshot(tmp_path):
    def digest(label):
        return exporter.sha256(label.encode()).hexdigest()

    identity = dict(scope='released_training', code_revision=exporter.PINNED_CODE,
                    settings_sha256=exporter.PINNED_SETTINGS, training_rooms=51,
                    # From the original seed-0 queue receipt.
                    geometry_sha256='a80f650062ea56dae2d3d8eb37d77d69f5851a7ff0a2638f455548769330ad12',
                    release=dict(split_sha256=exporter.PINNED_SPLIT))
    lineage = dict(identity, module_sha256={'surface_normal_finetuning.py': digest('file')})
    write_json(tmp_path / 'queue-identity.json', dict(identity, queue_code_sha256={'finetuning_queue.py': digest('queue')}))
    receipts = {}
    for arm, folder in exporter.ARM_PATHS.items():
        history = [dict(epoch=epoch, updates=128, point_rows=1044480, sample_ids_sha256=digest(str(epoch)),
                        valid_normal_rows=100 if arm == 'normals' else 0, segmentation_loss=.4,
                        normal_loss=.25 if arm == 'normals' else None, learning_rate=.001,
                        seconds=1.0, unapproved_metadata='MUST_NOT_EXPORT') for epoch in range(1, 71)]
        path = tmp_path / folder / 'epochs.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in history))
        receipts[arm] = dict(epoch=70, history=history, checkpoint_sha256=digest(arm), semantic_reload_verified=True)
    pair_digest = write_json(tmp_path / 'paired/receipt.json', dict(status='complete', area5_access=False,
                             paired_point_ids=True, checkpoint_rule='fixed_last', lineage=lineage,
                             settings=dict(epochs=70, samples_per_room=20, batch_size=8, points_per_block=1024,
                                           checkpoint_rule='fixed_last', seed=0, normal_loss_weight=.2),
                             arms={arm: receipts[arm] for arm in exporter.ARMS[:2]}))
    scratch_digest = write_json(tmp_path / 'scratch/receipt.json', dict(**receipts['scratch'],
                                status='complete', arm='scratch', lineage=dict(lineage,
                                initialization='seeded_random_encoder', paired_receipt_sha256=pair_digest)))
    return write_json(tmp_path / 'queue-receipt.json', dict(status='complete', scope='released_training',
                      area5_access=False, order=list(exporter.ARMS), paired_receipt_sha256=pair_digest,
                      scratch_receipt_sha256=scratch_digest,
                      checkpoints={arm: row['checkpoint_sha256'] for arm, row in receipts.items()}))


def arguments(tmp_path, digest):
    return ['--queue', str(tmp_path), '--output', str(tmp_path.parent / f'{tmp_path.name}-export'),
            '--mode', 'online', '--authorize-upload', '--approved-queue-sha256', digest]


def test_sealed_metrics_pass_with_only_metadata_and_scalar_logs(tmp_path, sealed_snapshot, monkeypatch):
    def local_sink(output, histories, config, identity, receipt, origin):
        assert set(histories) == set(exporter.ARMS)
        assert all(len(rows) == 70 for rows in histories.values())
        assert set(histories['baseline'][0]) == set(exporter.COUNTS + exporter.MEASURES)
        assert histories['normals'][0]['normal_valid_fraction'] == 100 / 1044480
        assert receipt == sealed_snapshot == config['queue_receipt_sha256']
        assert not list(tmp_path.rglob('*.pth'))
        assert 'MUST_NOT_EXPORT' not in (output / 'epoch-scalars.json').read_text()

    monkeypatch.setattr(exporter, 'forge_destination', lambda: 'https://fixture.invalid')
    monkeypatch.setattr(exporter, 'export_wandb', local_sink)
    exporter.main(arguments(tmp_path, sealed_snapshot))


@pytest.mark.parametrize('alteration,expected', [('approval', 'infrastructure approval'),
    ('seal', 'independently approved digest'), ('child', 'Arm receipt bytes differ'),
    ('epoch', 'complete epoch log differs'), ('fixture', 'requires released training')])
def test_reject_before_forge_contact(tmp_path, sealed_snapshot, alteration, expected, monkeypatch):
    def forbidden():
        pytest.fail('Forge must not be contacted for an invalid snapshot')

    monkeypatch.setattr(exporter, 'forge_destination', forbidden)
    args = arguments(tmp_path, sealed_snapshot)
    if alteration == 'approval':
        args.remove('--authorize-upload')
    elif alteration == 'seal':
        args[-1] = '0' * 64
    elif alteration == 'child':
        path = tmp_path / 'scratch/receipt.json'
        path.write_text(path.read_text() + '\n')
    elif alteration == 'epoch':
        path = tmp_path / 'scratch/epochs.jsonl'
        path.write_text(path.read_text().replace('"seconds": 1.0', '"seconds": 1.1', 1))
    else:
        path = tmp_path / 'queue-identity.json'
        path.write_text(path.read_text().replace('released_training', 'fixture', 1))
    with pytest.raises(ValueError, match=expected):
        exporter.main(args)


def test_offline_refuses_to_write_into_the_training_tree(tmp_path):
    with pytest.raises(ValueError, match='outside the queue snapshot'):
        exporter.main(['--queue', str(tmp_path), '--output', str(tmp_path / 'write-inside')])


def test_forge_guard_rejects_a_different_entity(monkeypatch):
    source = Path(__file__).resolve().parents[1] / 'src'
    monkeypatch.syspath_prepend(str(source))
    from ditr_dgcnn import tracking

    monkeypatch.setattr(tracking, 'destination', lambda: dict(project='mso-final', entity='different-team'))
    monkeypatch.setattr(tracking, 'verify_existing_project', lambda *a: pytest.fail('Other entity contacted'))
    with pytest.raises(ValueError, match='idl-team48/mso-final'):
        exporter.forge_destination()
