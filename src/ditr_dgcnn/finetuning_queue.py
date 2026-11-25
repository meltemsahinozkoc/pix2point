"""Run the primary paired study and the separate matched scratch comparator."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from .finetuning_data import ROOT, TrainingBlocks, load_release, read_heldout_room
from .matched_scratch import run_scratch, verified_scratch
from .paired_run_state import run_lock, write_json
from .score_paired_finetuning import SemanticFragments, score_rooms, sealed_models
from .splits import room_hash
from .surface_normal_finetuning import ARMS, Settings, approved_settings, load_semantic, run_pair


def checked_pair(path, release, settings, identity):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    pair = json.loads(raw)
    if (pair['status'] != 'complete' or pair['area5_access'] is not False
            or pair['paired_point_ids'] is not True or set(pair['arms']) != set(ARMS)
            or Settings.parse(pair['settings']) != settings or pair['checkpoint_rule'] != settings.checkpoint_rule
            or any(pair['lineage'][key] != identity[key] for key in identity if key != 'queue_code_sha256')):
        raise ValueError('Completed pair does not match the queue identity')
    if identity['scope'] == 'released_training':
        sealed_models(path, digest, release, 'cpu')
    else:
        for arm, row in pair['arms'].items():
            load_semantic(path.parent / arm / 'model_last.pth', row['checkpoint_sha256'],
                          expected_arm=arm, expected_lineage=pair['lineage'], expected_settings=settings)
    return pair, digest


def queue_identity(release, blocks, settings_sha, device, scope):
    return dict(release=release.identity, settings_sha256=settings_sha, scope=scope,
                training_room_sha256=room_hash(tuple(blocks.rooms)), training_rooms=len(blocks.rooms),
                geometry_sha256=sha256(json.dumps({room: cache.metadata['artifact_sha256']
                                                 for room, cache in blocks.targets.items()},
                                                sort_keys=True).encode()).hexdigest(),
                code_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                queue_code_sha256={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                   for name in ('finetuning_queue.py', 'matched_scratch.py')},
                device=str(device), torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)


@contextmanager
def queue_phase(state, phase):
    write_json(state, dict(status='running', phase=phase))
    try:
        yield
    except Exception as error:
        write_json(state, dict(status='failed', phase=phase, error=type(error).__name__))
        raise


def train_queue(release, blocks, settings, settings_sha, device, output, *, resume=False,
                stop=None, interval=100, fixture_probe=None):
    if (stop is not None and stop <= 0) or interval <= 0:
        raise ValueError('The pause and checkpoint intervals must be positive')
    scope = 'fixture' if fixture_probe is not None else 'released_training'
    if scope == 'released_training' and tuple(blocks.rooms) != tuple(release.train_records):
        raise ValueError('The queue requires all 51 released training rooms in manifest order')
    device = torch.device(device)
    identity = queue_identity(release, blocks, settings_sha, device, scope)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        contract = output / 'queue-identity.json'
        if resume:
            if json.loads(contract.read_text()) != identity:
                raise ValueError('Queue resume identity differs from the saved contract')
        else:
            write_json(contract, identity)

        seal = output / 'queue-receipt.json'
        state = output / 'queue-state.json'
        if seal.exists():
            raise ValueError('All three checkpoints are already sealed')
        paired_dir = output / 'paired'
        pair_path = paired_dir / 'receipt.json'
        started_pair = not pair_path.exists()
        if started_pair:
            with queue_phase(state, 'paired'):
                result = run_pair(release, blocks, settings, settings_sha, device, paired_dir,
                                  resume=paired_dir.exists(), stop_after_updates=stop,
                                  snapshot_interval=interval, fixture_probe=fixture_probe)
            if result['status'] == 'paused':
                status = dict(status='paused', phase=result['arm'])
                write_json(state, status)
                return status

        with queue_phase(state, 'verify_pair'):
            pair, pair_digest = checked_pair(pair_path, release, settings, identity)
        if started_pair and stop is not None:
            status = dict(status='paused', phase='scratch')
            write_json(state, status)
            return status

        scratch_dir = output / 'scratch'
        with queue_phase(state, 'scratch'):
            scratch = run_scratch(release, blocks, settings, device, scratch_dir, pair, pair_digest,
                                  stop=stop, interval=interval)
        if scratch is None:
            status = dict(status='paused', phase='scratch')
            write_json(state, status)
            return status
        result = dict(status='complete', scope=scope, area5_access=False, order=['baseline', 'normals', 'scratch'],
                      paired_receipt_sha256=pair_digest,
                      scratch_receipt_sha256=sha256((scratch_dir/'receipt.json').read_bytes()).hexdigest(),
                      checkpoints=dict(**{arm: row['checkpoint_sha256'] for arm, row in pair['arms'].items()},
                                       scratch=scratch['checkpoint_sha256']))
        write_json(seal, result)
        digest = sha256(seal.read_bytes()).hexdigest()
        write_json(state, dict(status='complete', phase='complete', queue_receipt_sha256=digest))
        return dict(result, queue_receipt_sha256=digest)


def sealed_queue(directory, approved_digest, release, device):
    raw = (directory / 'queue-receipt.json').read_bytes()
    if sha256(raw).hexdigest() != approved_digest:
        raise ValueError('Queue receipt does not match the independently approved digest')
    receipt = json.loads(raw)
    if (receipt['status'] != 'complete' or receipt['scope'] != 'released_training'
            or receipt['area5_access'] is not False or receipt['order'] != ['baseline', 'normals', 'scratch']):
        raise ValueError('Scoring requires all three fixed checkpoints from released training')
    scratch_dir = directory / 'scratch'
    pair_sha = receipt['paired_receipt_sha256']
    models, settings, pair = sealed_models(directory / 'paired' / 'receipt.json', pair_sha, release, device)
    scratch, scratch_receipt = verified_scratch(scratch_dir, pair, pair_sha, settings,
                                               expected_digest=receipt['scratch_receipt_sha256'])
    checkpoints = {arm: row['checkpoint_sha256'] for arm, row in pair['arms'].items()}
    checkpoints['scratch'] = scratch_receipt['checkpoint_sha256']
    if checkpoints != receipt['checkpoints']:
        raise ValueError('Fixed checkpoints differ from the sealed queue')
    models['scratch'] = SemanticFragments(scratch).to(device).eval()
    return models, settings, receipt


def smoke_queue(release, output, device):
    from .finetuning_data import build_geometry
    from .geometry import NormalSettings
    from .paired_finetuning_smoke import _fixture

    settings = Settings.parse(dict(seed=0, epochs=1, checkpoint_rule='fixed_last', samples_per_room=1,
                                   batch_size=2, points_per_block=32, block_size_m=1.5, voxel_size_m=.02,
                                   learning_rate=.001, min_learning_rate=.00001, weight_decay=.0001,
                                   dropout=.5, normal_loss_weight=.2, normal_head_widths=[],
                                   normal_settings=asdict(NormalSettings())))
    digest = sha256(json.dumps(asdict(settings), sort_keys=True).encode()).hexdigest()
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix='pix2point-scratch-fixture-') as temporary:
        work = Path(temporary)
        records = _fixture(work)
        source, geometry = work / 'source', work / 'geometry'
        build_geometry(source, geometry, records, settings.normal_settings)
        blocks = TrainingBlocks(source, geometry, records, settings)
        return train_queue(release, blocks, settings, digest, device, output, fixture_probe=lambda *unused: None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    score = commands.add_parser('score')
    smoke = commands.add_parser('smoke', help='Bounded synthetic training through all three stages')
    for command in (train, score, smoke):
        command.add_argument('--device', choices=('cpu', 'cuda'), required=True)
        command.add_argument('--output', type=Path, required=True)
    train.add_argument('--prepared', type=Path, required=True)
    train.add_argument('--geometry', type=Path, required=True)
    train.add_argument('--settings', type=Path, required=True)
    train.add_argument('--approved-settings-sha256', required=True)
    train.add_argument('--execute', action='store_true', required=True)
    train.add_argument('--resume', action='store_true')
    train.add_argument('--stop-after-updates', type=int,
                       help='Pause the active phase after this many updates or before starting scratch')
    train.add_argument('--checkpoint-every-updates', type=int, default=100)
    score.add_argument('--queue', type=Path, required=True)
    score.add_argument('--approved-receipt-sha256', required=True)
    score.add_argument('--prepared-area5', type=Path, required=True)
    score.add_argument('--confirm-area5', action='store_true', required=True)
    args = parser.parse_args(argv)
    release = load_release(args.bundle)
    if args.command in ('train', 'smoke'):
        if args.device == 'cuda':
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    if args.command == 'smoke':
        print(json.dumps(smoke_queue(release, args.output.resolve(), args.device), indent=2))
    elif args.command == 'train':
        settings = approved_settings(args.settings, args.approved_settings_sha256)
        blocks = TrainingBlocks(args.prepared.resolve(), args.geometry.resolve(), release.train_records, settings)
        receipt = train_queue(release, blocks, settings, args.approved_settings_sha256, args.device,
                              args.output.resolve(), resume=args.resume, stop=args.stop_after_updates,
                              interval=args.checkpoint_every_updates)
        print(json.dumps(receipt, indent=2))
    else:
        models, settings, receipt = sealed_queue(args.queue.resolve(), args.approved_receipt_sha256,
                                                  release, args.device)
        if args.output.exists():
            raise FileExistsError(args.output)
        root = args.prepared_area5.resolve()
        rooms = ((room_id, read_heldout_room(root, room_id, release.heldout_records))
                 for room_id in release.heldout_records)
        result = score_rooms(models, rooms, settings)
        if len(result['rooms']) != 68:
            raise ValueError('The released benchmark requires all 68 Area 5 rooms')
        arms = result['arms']
        result.update(role='sealed_area5_final_score_with_scratch', checkpoints=receipt['checkpoints'],
                      queue_receipt_sha256=args.approved_receipt_sha256,
                      distilled_minus_scratch_miou_pp=100 * (arms['baseline']['miou_13'] - arms['scratch']['miou_13']))
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')


if __name__ == '__main__':
    main()
