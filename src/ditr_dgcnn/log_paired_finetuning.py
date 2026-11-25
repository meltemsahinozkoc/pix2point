"""Export allowlisted scalar epoch logs for the IDL Team 48 Forge project."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path

from .surface_normal_finetuning import ARMS
from .tracking import FORGE_PROJECT, destination, verify_existing_project


SCALARS = ('epoch', 'updates', 'point_rows', 'valid_normal_rows', 'segmentation_loss', 'normal_loss', 'learning_rate', 'seconds')


def scalar_rows(lines):
    for index, line in enumerate(lines, 1):
        row = json.loads(line)
        scalar = {key: row[key] for key in SCALARS if row[key] is not None}
        if scalar.get('epoch') != index or any(type(v) not in (int, float) or not math.isfinite(v)
                                               for v in scalar.values()):
            raise ValueError('Invalid persisted scalar epoch history')
        if scalar.get('point_rows', 0) <= 0 or not 0 <= scalar.get('valid_normal_rows', 0) <= scalar['point_rows']:
            raise ValueError('Invalid target coverage counts')
        if 'normal_loss' in scalar:
            scalar['normal_valid_fraction'] = scalar['valid_normal_rows'] / scalar['point_rows']
        yield scalar


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('offline', 'online'), default='offline')
    parser.add_argument('--authorize-upload', action='store_true', help='Use only after the infrastructure owner approves upload')
    args = parser.parse_args(argv)
    identity = json.loads((args.run / 'run_identity.json').read_text())
    scope = identity['scope']
    logs = {arm: args.run / arm / 'epochs.jsonl' for arm in ARMS}
    histories = {arm: list(scalar_rows(path.read_text().splitlines())) if path.is_file() else []
                 for arm, path in logs.items()}
    if not any(histories.values()):
        raise ValueError('No completed, locally checkpointed epochs to export')
    target = dict(project=FORGE_PROJECT, entity='idl-team48')
    sdk_options = {}
    receipt_sha256 = None
    if args.mode == 'online':
        if not args.authorize_upload or scope != 'released_training':
            raise ValueError('Online upload requires infrastructure approval and a released training run')
        payload = (args.run / 'receipt.json').read_bytes()
        receipt = json.loads(payload)
        if receipt['status'] != 'complete' or receipt['lineage'] != identity or set(receipt['arms']) != set(ARMS):
            raise ValueError('Online export requires the original completed pair receipt')
        histories = {arm: list(scalar_rows(json.dumps(row) for row in receipt['arms'][arm]['history'])) for arm in ARMS}
        receipt_sha256 = sha256(payload).hexdigest()
        approved = destination()
        verify_existing_project(approved)
        target = dict(project=approved['project'], entity=approved['entity'])
        sdk_options['base_url'] = approved['base_url']
    import wandb
    if wandb.__version__ != '0.18.5' or wandb.run is not None:
        raise RuntimeError('Use a fresh pinned W&B 0.18.5 process')
    args.output.mkdir(parents=True, exist_ok=False)
    group = f"paired-surface-normals-{identity['settings_sha256'][:12]}"
    config = dict(scope=scope, settings_sha256=identity['settings_sha256'],
                  split_sha256=identity['release']['split_sha256'], code_revision=identity['code_revision'])
    for arm, rows in histories.items():
        if not rows:
            continue
        run_id = sha256(json.dumps([identity, receipt_sha256, arm], sort_keys=True).encode()).hexdigest()[:24]
        settings = wandb.Settings(console='off', disable_git=True, disable_code=True, disable_job_creation=True,
                                  _disable_machine_info=True, _disable_stats=True, _disable_meta=True,
                                  _save_requirements=False, host='pix2point', **sdk_options)
        with wandb.init(**target, id=run_id, mode=args.mode, group=group, job_type='fine-tune', name=arm,
                        config=config, settings=settings, dir=str(args.output), save_code=False,
                        sync_tensorboard=False, resume='allow' if args.mode == 'online' else None) as run:
            if args.mode == 'online' and (run.id != run_id or run.project != target['project']
                                          or run.entity != target['entity']):
                raise RuntimeError('W&B did not initialize the confirmed run and destination')
            for row in rows:
                run.log(row, step=row['epoch'])
    print(f'{args.mode}: exported only allowlisted epoch scalars for {group}')


if __name__ == '__main__':
    main()
