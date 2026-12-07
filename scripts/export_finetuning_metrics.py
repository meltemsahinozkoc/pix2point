#!/usr/bin/env python3
"""Export checkpointed Pix2Point epoch scalars from a separate metrics snapshot.

Copy queue-identity.json and each arm's epochs.jsonl with their relative paths.
Online export also requires queue-receipt.json and both child receipts. The
approved queue receipt attests checkpoint identities, so this exporter needs
neither checkpoint contents nor dataset files.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys


ARMS = ('baseline', 'normals', 'scratch')
ARM_PATHS = {'baseline': 'paired/baseline', 'normals': 'paired/normals', 'scratch': 'scratch'}
ENTITY, PROJECT = 'idl-team48', 'mso-final'
PINNED_CODE = 'efa4af17d8f129d756b032c207720303934e4be0'
PINNED_SETTINGS = 'd5f06baf73a7ba3a193a965350196ecf12e3562b9323a837b9f675cdfa6eba06'
PINNED_SPLIT = '41f5b76fadd74fc3b2005c4deae4465bc5a8e8eabc565bbaf6b031b895070ada'
PINNED_GEOMETRY = 'a80f650062ea56dae2d3d8eb37d77d69f5851a7ff0a2638f455548769330ad12'
COUNTS = ('epoch', 'updates', 'point_rows', 'valid_normal_rows')
MEASURES = ('segmentation_loss', 'learning_rate', 'seconds')


def digest_field(value, length=64):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{%d}' % length, value) is None:
        raise ValueError('Invalid digest in the metrics snapshot')
    return value


def read_metrics(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 1024 ** 2:
        raise ValueError('Expected a small regular receipt or scalar log in the metrics snapshot')
    return path.read_bytes()


def checked_history(path, arm):
    rows = [json.loads(line) for line in read_metrics(path).splitlines()]
    result = []
    for epoch, row in enumerate(rows, 1):
        values = {field: row[field] for field in COUNTS + MEASURES}
        if (any(type(values[key]) is not int for key in COUNTS) or values['epoch'] != epoch
                or min(values['updates'], values['point_rows']) < 1
                or not 0 <= values['valid_normal_rows'] <= values['point_rows']):
            raise ValueError('Invalid checkpointed epoch number or point count')
        if arm == 'normals':
            values['normal_loss'] = row['normal_loss']
            values['normal_valid_fraction'] = values['valid_normal_rows'] / values['point_rows']
        elif row['normal_loss'] is not None or values['valid_normal_rows'] != 0:
            raise ValueError('Semantic-only arm has an auxiliary measurement')
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError('Invalid persisted epoch scalar')
        digest_field(row['sample_ids_sha256'])
        result.append(values)
    return rows, result


def verified_seal(root, identity, approved, histories):
    seal_bytes = read_metrics(root / 'queue-receipt.json')
    if sha256(seal_bytes).hexdigest() != digest_field(approved):
        raise ValueError('Queue receipt differs from the independently approved digest')
    seal = json.loads(seal_bytes)
    if (seal['status'] != 'complete' or seal['scope'] != 'released_training'
            or seal['area5_access'] is not False or seal['order'] != list(ARMS)
            or set(seal['checkpoints']) != set(ARMS)):
        raise ValueError('Online export requires the sealed three-arm released training queue')
    pair_bytes = read_metrics(root / 'paired/receipt.json')
    scratch_bytes = read_metrics(root / 'scratch/receipt.json')
    pair_sha = sha256(pair_bytes).hexdigest()
    if pair_sha != seal['paired_receipt_sha256'] or sha256(scratch_bytes).hexdigest() != seal['scratch_receipt_sha256']:
        raise ValueError('Arm receipt bytes differ from the sealed queue')
    pair, scratch = json.loads(pair_bytes), json.loads(scratch_bytes)
    contract = {k: v for k, v in identity.items() if k != 'queue_code_sha256'}
    scratch_contract = dict(pair['lineage'], initialization='seeded_random_encoder', paired_receipt_sha256=pair_sha)
    settings = pair['settings']
    if (contract['scope'] != 'released_training' or contract['code_revision'] != PINNED_CODE
            or contract['settings_sha256'] != PINNED_SETTINGS or contract['training_rooms'] != 51
            or contract['release']['split_sha256'] != PINNED_SPLIT or contract['geometry_sha256'] != PINNED_GEOMETRY
            or any(pair['lineage'].get(k) != value for k, value in contract.items())
            or pair['status'] != 'complete' or pair['checkpoint_rule'] != 'fixed_last'
            or pair['paired_point_ids'] is not True or pair['area5_access'] is not False
            or set(pair['arms']) != set(ARMS[:2]) or scratch['status'] != 'complete'
            or scratch['arm'] != 'scratch' or scratch['lineage'] != scratch_contract
            or tuple(settings[k] for k in ('epochs', 'samples_per_room', 'batch_size', 'points_per_block',
                                            'checkpoint_rule', 'seed', 'normal_loss_weight'))
            != (70, 20, 8, 1024, 'fixed_last', 0, .2)):
        raise ValueError('Queue or child receipt differs from the pinned seed-0 experiment')
    samples = []
    for arm, receipt in dict(**pair['arms'], scratch=scratch).items():
        history = histories[arm]
        if (receipt['epoch'] != 70 or receipt['semantic_reload_verified'] is not True
                or digest_field(receipt['checkpoint_sha256']) != seal['checkpoints'][arm]
                or len(history) != 70 or history != receipt['history']
                or any((r['updates'], r['point_rows']) != (128, 1044480) for r in history)):
            raise ValueError(f'{arm} checkpoint or complete epoch log differs from its sealed receipt')
        samples.append([(row['sample_ids_sha256'], row['learning_rate']) for row in history])
    if any(rows != samples[0] for rows in samples[1:]):
        raise ValueError('Sealed arms have different point sampling or learning-rate histories')


def forge_destination():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from ditr_dgcnn.tracking import destination, verify_existing_project
    approved = destination()
    if (approved['entity'], approved['project']) != (ENTITY, PROJECT):
        raise ValueError(f'Only the approved {ENTITY}/{PROJECT} destination is allowed')
    import wandb
    if wandb.__version__ != '0.18.5' or wandb.run is not None:
        raise RuntimeError('Use a fresh W&B 0.18.5 process')
    verify_existing_project(approved)
    return approved['base_url']


def isolated_offline_settings(output):
    for name in tuple(os.environ):
        if name.startswith('WANDB_'):
            del os.environ[name]
    config = output / '.wandb-settings'
    config.mkdir(mode=0o700)
    empty = config / 'netrc'
    empty.touch(mode=0o600)
    os.environ.update(WANDB_MODE='offline', WANDB_CONFIG_DIR=str(config), NETRC=str(empty))


def export_wandb(output, histories, config, identity, approved, origin):
    online = origin is not None
    if not online:
        isolated_offline_settings(output)
    os.environ['WANDB_ERROR_REPORTING'] = 'false'
    import wandb
    if wandb.__version__ != '0.18.5' or wandb.run is not None:
        raise RuntimeError('Use a fresh W&B 0.18.5 process')
    group_id = approved or sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    group = f'pix2point-finetuning-{group_id[:12]}'
    sdk = {'base_url': origin} if online else {}
    mode = 'online' if online else 'offline'
    for arm, rows in histories.items():
        if not rows:
            continue
        run_id = sha256(f'{group_id}:{arm}'.encode()).hexdigest()[:24]
        settings = wandb.Settings(silent=True, console='off', disable_git=True, disable_code=True, disable_job_creation=True,
                                  _disable_machine_info=True, _disable_stats=True, _disable_meta=True,
                                  _save_requirements=False, host='pix2point', **sdk)
        with wandb.init(project=PROJECT, entity=ENTITY, id=run_id, mode=mode, group=group, job_type='fine-tune',
                        name=arm, config=config, settings=settings, dir=str(output), save_code=False,
                        sync_tensorboard=False, resume='allow' if online else None) as run:
            if online and (run.disabled or run.id != run_id or run.project != PROJECT or run.entity != ENTITY
                           or run.group != group or run.settings.mode != mode
                           or run.settings.base_url.rstrip('/') != origin):
                raise RuntimeError('W&B did not initialize the confirmed run and destination')
            for row in rows:
                if not online or row['epoch'] >= run.step:
                    run.log(row, step=row['epoch'], commit=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, required=True, help='Read-only snapshot of queue metadata and epoch logs')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory outside the queue snapshot')
    parser.add_argument('--mode', choices=('offline', 'online'), default='offline')
    parser.add_argument('--authorize-upload', action='store_true', help='Use only after infrastructure approval')
    parser.add_argument('--approved-queue-sha256', help='Independently approved completed queue receipt digest')
    args = parser.parse_args(argv)
    root, output = args.queue.resolve(), args.output.resolve()
    if root == output or root in output.parents or output.exists():
        raise ValueError('Output must be a fresh directory outside the queue snapshot')
    online = args.mode == 'online'
    if online and (not args.authorize_upload or not args.approved_queue_sha256):
        raise ValueError('Online export requires infrastructure approval and the approved queue receipt digest')
    identity = json.loads(read_metrics(root / 'queue-identity.json'))
    config = dict(scope=identity['scope'], settings_sha256=digest_field(identity['settings_sha256']),
                  split_sha256=digest_field(identity['release']['split_sha256']),
                  code_revision=digest_field(identity['code_revision'], 40))
    if config['scope'] not in ('fixture', 'released_training') or (online and config['scope'] != 'released_training'):
        raise ValueError('Online export requires released training')
    raw, scalars = {}, {}
    for arm, folder in ARM_PATHS.items():
        path = root / folder / 'epochs.jsonl'
        raw[arm], scalars[arm] = checked_history(path, arm) if online or path.exists() else ([], [])
    if not any(scalars.values()):
        raise ValueError('No completed, checkpointed epochs in the snapshot')
    origin = None
    approved = args.approved_queue_sha256 if online else None
    if online:
        verified_seal(root, identity, approved, raw)
        origin = forge_destination()
        config['queue_receipt_sha256'] = approved
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    (output / 'epoch-scalars.json').write_text(json.dumps(dict(identity=config, arms=scalars), indent=2) + '\n')
    export_wandb(output, scalars, config, identity, approved, origin)
    print(json.dumps(dict(mode=args.mode, completed_epochs={arm: len(rows) for arm, rows in scalars.items()})))


if __name__ == '__main__':
    main()
