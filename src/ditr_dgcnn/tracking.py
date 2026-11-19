"""Explicit destination, metric allowlists and local phase receipts for final jobs."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
import time
import uuid


FORGE_PROJECT = 'mso-final'
active_phase = ContextVar('active_final_phase')


def destination(*, offline=False, environ=None):
    env = os.environ if environ is None else environ
    mode = 'offline' if offline else 'online'
    if env.get('WANDB_MODE') != mode:
        raise ValueError(f'Final tracking requires explicit WANDB_MODE={mode} and a confirmed WANDB_BASE_URL, WANDB_ENTITY and WANDB_PROJECT')
    base = env.get('WANDB_BASE_URL', '').rstrip('/')
    url = urlsplit(base)
    if (any(env.get(k) for k in ('WANDB_SWEEP_ID', 'WANDB_CONFIG_PATHS', 'WANDB_NOTES', 'WANDB_TAGS'))
            or env.get('WANDB_LAUNCH') or env.get('WANDB_RESUME') == 'auto'):
        raise ValueError('Official tracking requires a standalone run with explicit config')
    if (url.scheme != 'https' or not url.hostname or url.username or url.password
            or url.path or url.query or url.fragment):
        raise ValueError('Set WANDB_BASE_URL to the team-confirmed HTTPS SDK origin')
    entity, project = env.get('WANDB_ENTITY', ''), env.get('WANDB_PROJECT', '')
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', v) for v in (entity, project)):
        raise ValueError('Set WANDB_ENTITY and WANDB_PROJECT to the confirmed destination')
    if not offline and project != FORGE_PROJECT:
        raise ValueError(f'Official Forge project must be {FORGE_PROJECT}')
    if not offline and env.get('PIX2POINT_WANDB_CONFIRMED') != '1':
        raise ValueError('Confirm the SDK origin, entity and project with the team and set PIX2POINT_WANDB_CONFIRMED=1')
    return dict(mode=mode, base_url=base, entity=entity, project=project)


def verify_existing_project(target):
    """A project() handle alone performs no lookup in the pinned SDK."""
    if target['mode'] != 'online' or target != destination():
        raise ValueError('Project lookup requires the explicitly confirmed online destination')
    os.environ['WANDB_ERROR_REPORTING'] = 'false'
    import wandb
    api = wandb.Api(overrides={'base_url': target['base_url']}, timeout=15)
    if not any(p.name == target['project'] and p.entity == target['entity']
               for p in api.projects(entity=target['entity'])):
        raise ValueError('The owner-created mso-final project is missing or inaccessible at the confirmed SDK destination')


def phase_identity(cfg):
    return dict(group=f"pix2point-area5-{cfg['backbone']}-seed{cfg['seed']}-labels{cfg['budget']}",
                arm=cfg['condition'], phase=cfg['stage'], seed=cfg['seed'], labels=cfg['budget'],
                backbone=cfg['backbone'], split_sha256=cfg['split_sha256'])


def write_receipt(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def completed_artifact(path, cfg, target, phase, key):
    from .cache import sha256
    path = Path(path)
    receipt = json.loads((path.parent.parent / 'tracking.json').read_text())
    expected = {**target, **phase_identity(dict(cfg, stage=phase))}
    # An encoder may be reused across budgets under the existing transfer contract.
    if phase == 'pretrain' and receipt.get('labels') != cfg['budget']:
        for field in ('labels', 'group', 'split_sha256'):
            expected.pop(field)
    if (receipt.get('status') != 'finished' or not receipt.get('run_id')
            or any(receipt.get(k) != v for k, v in expected.items())
            or receipt.get('summary', {}).get(key) != sha256(path)):
        raise ValueError(f'Checkpoint differs from completed tracked {phase} artifact')
    return receipt


def confirm_finished(path, target, *, delays=(0, 2, 4, 8, 16)):
    """Retry only remote verification. Never initialize a run or repeat a phase."""
    os.environ['WANDB_ERROR_REPORTING'] = 'false'
    import wandb
    record = json.loads(path.read_text())
    if (target['mode'] != 'online' or any(record.get(k) != v for k,v in target.items())
            or record['status'] not in ('awaiting_readback', 'finished')):
        raise ValueError('Receipt is not a completed online phase at this destination')
    run_id = record['run_id']
    for delay in delays:
        if delay:
            time.sleep(delay)
        try:
            api = wandb.Api(overrides={'base_url': target['base_url']}, timeout=15)
            remote = api.run(f"{target['entity']}/{target['project']}/{run_id}")
            if remote.id != run_id or remote.state != 'finished':
                raise ValueError('Run identity or completion state differs')
            for key, value in record['summary'].items():
                actual = remote.summary.get(key)
                if isinstance(value, float) and isinstance(actual, (int, float)):
                    if math.isclose(value, actual, rel_tol=1e-6, abs_tol=1e-8):
                        continue
                if actual != value:
                    raise ValueError(f'Missing or different W&B summary field {key}')
            break
        except (wandb.errors.CommError, ValueError) as error:
            last_error = error
    else:
        raise RuntimeError(f'W&B readback pending for {run_id}; retry verification from tracking.json') from last_error
    record['status'] = 'finished'
    write_receipt(path, record)


@contextmanager
def tracked_phase(cfg, target, output, *, resume=False):
    os.environ['WANDB_ERROR_REPORTING'] = 'false'
    import wandb
    if wandb.__version__ != '0.18.5':
        raise RuntimeError('Final tracking requires wandb==0.18.5')
    if wandb.run is not None:
        raise RuntimeError('A W&B run is already active')
    path = Path(output) / 'tracking.json'
    identity = {**target, **phase_identity(cfg)}
    if resume:
        previous = json.loads(path.read_text())
        if (previous['status'] in ('finished', 'awaiting_readback') or target['mode'] != 'online'
                or any(previous.get(k) != v for k, v in identity.items())):
            raise ValueError('Resume requires identical online tracking and provenance')
        run_id = previous['run_id']
    else:
        if path.exists():
            raise FileExistsError(path)
        run_id = uuid.uuid4().hex
    if target['mode'] == 'online':
        verify_existing_project(target)
    record = dict(identity, run_id=run_id, status='starting')
    write_receipt(path, record)
    run = None
    try:
        settings = wandb.Settings(base_url=target['base_url'], console='off', save_code=False,
                                  disable_git=True, disable_code=True, disable_job_creation=True,
                                  _disable_machine_info=True, _disable_stats=True, _disable_meta=True,
                                  _save_requirements=False, host='pix2point')
        run = wandb.init(project=target['project'], entity=target['entity'], id=run_id,
                         group=identity['group'], job_type=identity['phase'], mode=target['mode'],
                         name=f"{identity['arm']}-{identity['phase']}-seed{identity['seed']}",
                         config=phase_identity(cfg), settings=settings, dir=str(output),
                         resume=('must' if resume else 'never') if target['mode']=='online' else None,
                         save_code=False, sync_tensorboard=False)
        if (run is None or run.disabled is True or run.id != run_id or run.group != identity['group']
                or run.job_type != identity['phase'] or run.entity != target['entity']
                or run.project != target['project'] or run.settings.base_url.rstrip('/') != target['base_url']
                or run.settings.mode != target['mode']):
            raise RuntimeError('W&B did not initialize the requested run and destination')
        record['status'] = 'running'
        write_receipt(path, record)
        summary = {}
        token = active_phase.set((run, summary))
        try:
            yield run, summary
        finally:
            active_phase.reset(token)
        if not summary:
            raise RuntimeError('Missing phase result for W&B')
        run.summary.update(summary)
        record.update(status='awaiting_readback' if target['mode']=='online' else 'finishing', summary=summary)
        write_receipt(path, record)
        finished_run, run = run, None
        finished_run.finish(exit_code=0)
        if target['mode'] == 'online':
            confirm_finished(path, target)
        else:
            record['status'] = 'finished'
            write_receipt(path, record)
    except BaseException:
        if record['status'] != 'awaiting_readback':
            record['status'] = 'failed'
            write_receipt(path, record)
        if run is not None:
            run.finish(exit_code=1)
        raise

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Verify an already completed phase by its recorded W&B ID')
    parser.add_argument('--verify-finished', type=Path, required=True, metavar='TRACKING_JSON')
    confirm_finished(parser.parse_args().verify_finished, destination())
