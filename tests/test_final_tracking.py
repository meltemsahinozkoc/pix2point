"""Inspect the actual pinned SDK record stream and exercise failure handling."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from test_cached_ditr_protocol import assets

from ditr_dgcnn.tracking import phase_identity, tracked_phase, confirm_finished, destination


def verify_spool(directory, cfg):
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk import teardown
    from wandb.sdk.internal.datastore import DataStore
    receipt = json.loads((directory/'tracking.json').read_text())
    assert receipt['status'] == 'finished' and receipt['mode'] == 'offline'
    assert phase_identity(cfg).items() <= receipt.items()
    # The offline SDK can return from finish() before its writer flushes the run file.
    teardown()
    spool, = directory.glob('wandb/offline-run-*/run-*.wandb')
    assert str(Path(cfg['split_path']).parent).encode() not in spool.read_bytes()
    assert not any((spool.parent/'files').glob('**/*.pth'))
    assert not any((spool.parent/'files').glob('**/*.npy'))
    store = DataStore()
    store.open_for_scan(str(spool))
    history, summary, ids = set(), set(), set()
    try:
        while data := store.scan_data():
            record = Record.FromString(data)
            kind = record.WhichOneof('record_type')
            if kind == 'run':
                ids.add(record.run.run_id)
                assert record.run.run_group == receipt['group']
                assert record.run.job_type == receipt['phase']
                assert record.run.entity == receipt['entity'] and record.run.project == receipt['project']
                config = {r.key for r in record.run.config.update}
                assert config <= set(phase_identity(cfg)) | {'_wandb'}
            if kind == 'history':
                history.update(item.key or '.'.join(item.nested_key) for item in record.history.item)
            if kind == 'summary':
                summary.update(item.key or '.'.join(item.nested_key) for item in record.summary.update)
            assert kind not in ('artifact', 'output', 'output_raw', 'stats')
            if kind == 'files':
                assert all(item.path in ('config.yaml', 'wandb-summary.json') for item in record.files.files)
    finally:
        store.close()
    assert ids == {receipt['run_id']}
    assert set(receipt['summary']) <= summary
    return history, summary


CONFIG = dict(condition='scratch', stage='supervised', seed=0, budget=25, backbone='dgcnn', split_sha256='a'*64)
TARGET = dict(base_url='https://offline.invalid', entity='synthetic', project='ci', mode='offline')


@pytest.mark.parametrize('problem', ['init', 'id', 'log', 'finish', 'no_metrics'])
def test_sdk_errors_stop_phase(problem, monkeypatch, tmp_path):
    import wandb
    run = Mock()
    def init(**kw):
        if problem == 'init':
            raise RuntimeError('init failed')
        run.id = 'wrong' if problem == 'id' else kw['id']
        run.group, run.job_type = kw['group'], kw['job_type']
        run.project, run.entity = kw['project'], kw['entity']
        run.settings = SimpleNamespace(**TARGET)
        return run
    monkeypatch.setattr(wandb, 'init', init)
    if problem == 'finish':
        run.finish.side_effect = RuntimeError('finish failed')
    if problem == 'log':
        run.log.side_effect = RuntimeError('log failed')
    with pytest.raises(RuntimeError):
        with tracked_phase(CONFIG, TARGET, tmp_path) as (active, summary):
            active.log({'loss': 2.})
            if problem != 'no_metrics':
                summary['loss'] = 2.
    assert json.loads((tmp_path/'tracking.json').read_text())['status'] == 'failed'


def test_remote_readback_retries_only_verification(tmp_path, monkeypatch):
    import wandb
    target = dict(TARGET, mode='online')
    path = tmp_path/'tracking.json'
    receipt = dict(target, run_id='abc', status='awaiting_readback', summary=dict(miou=0.123456789, points=123))
    path.write_text(json.dumps(receipt))
    api = Mock()
    api.run.side_effect = [ValueError('not visible'), SimpleNamespace(id='abc',state='finished',
                           summary=dict(miou=0.12345679, points=123))]
    monkeypatch.setattr(wandb, 'Api', lambda **kwargs: api)
    confirm_finished(path, target, delays=(0, 0))
    assert json.loads(path.read_text())['status'] == 'finished'
    path.write_text(json.dumps(receipt))
    api.run.side_effect = None
    api.run.return_value = SimpleNamespace(id='abc', state='finished', summary=dict(miou=.9, points=123))
    with pytest.raises(RuntimeError, match='readback pending'):
        confirm_finished(path, target, delays=(0,))
    assert json.loads(path.read_text()) == receipt


@pytest.mark.parametrize('change', [
    {'WANDB_MODE': 'offline'}, {'WANDB_MODE': 'disabled'}, {'WANDB_PROJECT': ''},
    {'WANDB_ENTITY': ''}, {'WANDB_PROJECT': 'wrong-project'}, {'PIX2POINT_WANDB_CONFIRMED': ''}, {'WANDB_BASE_URL': ''},
    {'WANDB_BASE_URL': 'https://ui.invalid/wandb/idl-team48'},
    {'WANDB_BASE_URL': 'https://private@api.invalid'}, {'WANDB_CONFIG_PATHS': 'unrequested.yaml'},
])
def test_official_destination_fails_closed(change):
    env = dict(WANDB_MODE='online', WANDB_PROJECT='mso-final', WANDB_ENTITY='synthetic-team',
               WANDB_BASE_URL='https://sdk.invalid', PIX2POINT_WANDB_CONFIRMED='1')
    assert destination(environ=env)['project'] == 'mso-final'
    with pytest.raises(ValueError):
        destination(environ={**env, **change})


def test_comparison_argv_and_child_failure(assets, monkeypatch, tmp_path, capsys):
    from ditr_dgcnn import comparison
    from ditr_dgcnn.protocol import create_protocol, sha256
    import subprocess
    split = tmp_path/'trusted split.json'
    create_protocol(assets.source, assets.index, label_percent=25, output=split)
    output = tmp_path/'run outputs'
    for key, val in dict(S3DIS_CACHE_ROOT=assets.source, ALIGNED_INDEX=assets.index,
                         GEOMETRY_ROOT=tmp_path, FINAL_OUTPUT_ROOT=output, S3DIS_SPLIT=split).items():
        monkeypatch.setenv(key, str(val))
    monkeypatch.delenv('PIX2POINT_TRUSTED_SPLIT_SHA256', raising=False)
    comparison.main(['--dry-run'])
    preview = json.loads(capsys.readouterr().out)
    assert preview['tracking'] is None and preview['required_wandb_mode'] == 'online'
    rows = preview['jobs']
    assert len(rows) == 11
    from ditr_dgcnn.final_config import CONDITIONS
    for arm in CONDITIONS:
        phases = ['supervised','evaluate'] if arm=='scratch' else ['pretrain','supervised','evaluate']
        assert [r['phase'] for r in rows if r['arm']==arm] == phases
    for row in rows:
        arm, phase = row['arm'], row['phase']
        assert row['group'] == 'pix2point-area5-dgcnn-seed0-labels25'
        cmd = row['execute']
        for key, val in [('condition',arm), ('backbone','dgcnn'), ('labels','25'), ('seed','0'),
                         ('source-root', str(assets.source)), ('split-manifest', str(split)),
                         ('teacher-index', str(assets.index)), ('geometry-root', str(tmp_path)),
                         ('expected-split-sha256', sha256(split))]:
            for argv in [cmd, row['preflight']]:
                assert argv[argv.index('--'+key)+1] == val
        assert '--trusted-split-sha256' not in cmd
        assert cmd[3] == phase and cmd[-1] == '--execute'
        assert cmd[cmd.index('--output')+1] == row['output']
        if phase=='supervised' and arm!='scratch':
            assert Path(cmd[cmd.index('--encoder')+1]) == Path(row['output']).parent/'pretrain/model/encoder_last.pth'
        else:
            assert '--encoder' not in cmd
        if phase=='evaluate':
            assert Path(cmd[cmd.index('--checkpoint')+1]) == Path(row['output']).parent/'model/model_best.pth'
            assert '--confirm-benchmark' in cmd
    monkeypatch.setattr(comparison, 'destination', lambda: dict(TARGET,mode='online'))
    monkeypatch.setattr(comparison, 'check_runtime', lambda: None)
    monkeypatch.setattr(comparison, 'verify_existing_project', lambda target: None)
    # A child fails during preflight. No phase or registry may be created.
    monkeypatch.setattr(comparison.subprocess, 'check_output', lambda *a, **k: 'f'*40)
    spy = Mock(side_effect=[None, subprocess.CalledProcessError(2, rows[1]['preflight'])])
    monkeypatch.setattr(comparison.subprocess,'run',spy)
    with pytest.raises(subprocess.CalledProcessError):
        comparison.main(['--execute','--confirm-benchmark'])
    assert [c.args[0] for c in spy.call_args_list] == [r['preflight'] for r in rows[:2]]
    assert all(c.kwargs == {'check': True} for c in spy.call_args_list)
    assert not output.exists()

    # Simulate successful preflights followed by a failed supervised child.
    spy.reset_mock()
    spy.side_effect = [None] * len(rows) + [subprocess.CalledProcessError(1, rows[0]['execute'])]
    with pytest.raises(subprocess.CalledProcessError):
        comparison.main(['--execute', '--confirm-benchmark'])
    assert [c.args[0] for c in spy.call_args_list] == [r['preflight'] for r in rows] + [rows[0]['execute']]
    assert json.loads((output/'seed0-labels25.json').read_text())['split_sha256'] == sha256(split)
    spy.reset_mock()
    spy.side_effect = None
    comparison.main(['--execute', '--confirm-benchmark'])
    assert [c.args[0] for c in spy.call_args_list] == [r['preflight'] for r in rows] + [r['execute'] for r in rows]
    receipt = output/'seed0-labels25.json'
    receipt.write_text(json.dumps({'split_sha256': 'wrong'}))
    spy.reset_mock()
    with pytest.raises(SystemExit):
        comparison.main(['--execute', '--confirm-benchmark'])
    spy.assert_not_called()


def test_resume_rejects_changed_provenance_and_keeps_run_id(tmp_path, monkeypatch):
    import wandb
    online = dict(TARGET, mode='online')
    receipt = {**online, **phase_identity(CONFIG), 'run_id': 'original', 'status': 'failed'}
    path = tmp_path/'tracking.json'
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr('ditr_dgcnn.tracking.verify_existing_project', lambda target: None)
    init = Mock(side_effect=RuntimeError('intentional init failure'))
    monkeypatch.setattr(wandb, 'init', init)
    with pytest.raises(ValueError, match='identical online tracking and provenance'):
        with tracked_phase(dict(CONFIG, split_sha256='b'*64), online, tmp_path, resume=True):
            pytest.fail('should stop before init')
    init.assert_not_called()
    assert json.loads(path.read_text()) == receipt
    with pytest.raises(RuntimeError, match='intentional init failure'):
        with tracked_phase(CONFIG, online, tmp_path, resume=True):
            pytest.fail('should not start')
    assert init.call_args.kwargs['id'] == 'original' and init.call_args.kwargs['resume'] == 'must'

def test_existing_project_required_before_initializing(monkeypatch, tmp_path):
    import wandb
    from ditr_dgcnn import tracking
    target = dict(TARGET, mode='online', project='mso-final')
    monkeypatch.setattr(tracking, 'destination', lambda: target)
    api = Mock()
    monkeypatch.setattr(wandb, 'Api', lambda **kw: api)
    init = Mock()
    monkeypatch.setattr(wandb, 'init', init)
    api.projects.return_value = [SimpleNamespace(entity=target['entity'], name='different')]
    with pytest.raises(ValueError, match='missing or inaccessible'):
        with tracked_phase(CONFIG, target, tmp_path):
            pytest.fail('should stop before init')
    init.assert_not_called()
    assert not (tmp_path/'tracking.json').exists()
    api.projects.return_value = [SimpleNamespace(entity=target['entity'], name='mso-final')]
    tracking.verify_existing_project(target)
    api.projects.assert_called_with(entity=target['entity'])
