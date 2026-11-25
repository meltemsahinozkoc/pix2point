"""Paired, training-only fine-tuning for the current Pix2Point course experiment."""
import argparse
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ._vendor.models import DGCNNSeg, load_encoder
from .cache import sha256 as file_sha256
from .finetuning_data import ROOT, TrainingBlocks, build_geometry, load_release, prepare_training_room
from .geometry import NormalSettings
from .objectives import normal_loss
from .paired_run_state import (atomic_write, read_snapshot, restore_random_state, run_lock,
                               snapshot, write_json)
from .splits import room_hash


FORMAT = 'pix2point-paired-finetune-fixed-last-v1'
ARMS = ('baseline', 'normals')
NEIGHBORS = 20  # Architecture of the pinned encoder.


@dataclass(frozen=True)
class Settings:
    seed: int
    epochs: int
    checkpoint_rule: str
    samples_per_room: int
    batch_size: int
    points_per_block: int
    block_size_m: float
    voxel_size_m: float
    learning_rate: float
    min_learning_rate: float
    weight_decay: float
    dropout: float
    normal_loss_weight: float
    normal_head_widths: tuple
    normal_settings: NormalSettings

    @classmethod
    def parse(cls, document):
        if not isinstance(document, dict) or set(document) != {field.name for field in fields(cls)}:
            raise ValueError('Every course setting must be supplied explicitly')
        document = dict(document)
        for name, minimum in dict(seed=0, epochs=1, samples_per_room=1, batch_size=1,
                                  points_per_block=NEIGHBORS).items():
            if type(document[name]) is not int or document[name] < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if document['seed'] >= 2**32:
            raise ValueError('Seed must fit in an unsigned 32-bit integer')
        for name in ('block_size_m', 'voxel_size_m', 'learning_rate', 'min_learning_rate',
                     'weight_decay', 'dropout', 'normal_loss_weight'):
            if type(document[name]) not in (int, float) or not math.isfinite(document[name]) or document[name] < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if (min(document[name] for name in ('block_size_m', 'learning_rate', 'normal_loss_weight')) <= 0
                or document['min_learning_rate'] > document['learning_rate'] or document['dropout'] >= 1):
            raise ValueError('Invalid sampling, learning rate, dropout or normal weight')
        if document['checkpoint_rule'] != 'fixed_last':
            raise ValueError('Only a fixed-last checkpoint is supported by the training-only entry point')
        widths = document['normal_head_widths']
        if not isinstance(widths, (list, tuple)) or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError('normal_head_widths must list positive hidden widths, or be empty for a linear head')
        document['normal_head_widths'] = tuple(widths)
        normal_settings = document['normal_settings']
        if not isinstance(normal_settings, dict) or set(normal_settings) != {f.name for f in fields(NormalSettings)}:
            raise ValueError('All PCA target settings must be supplied explicitly')
        document['normal_settings'] = NormalSettings(**normal_settings)
        return cls(**document)


def approved_settings(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError('Settings do not match the independently approved SHA-256')
    return Settings.parse(json.loads(data))


class FineTuningModel(nn.Module):
    def __init__(self, dropout, widths=None):
        super().__init__()
        self.student = DGCNNSeg(dropout=dropout)
        if widths is not None:
            # Preserve the paired semantic initialization and subsequent RNG stream.
            with torch.random.fork_rng(devices=[]):
                channels = (self.student.encoder.out_dim, *widths)
                layers = []
                for n_in, n_out in zip(channels, channels[1:]):
                    layers.extend((nn.Conv1d(n_in, n_out, 1), nn.LeakyReLU(0.2)))
                self.normal_head = nn.Sequential(*layers, nn.Conv1d(channels[-1], 3, 1))

    def forward(self, xyzrgb):
        points = xyzrgb.size(2)
        if not self.training and 0 < points <= NEIGHBORS:
            indices = torch.arange(NEIGHBORS + 1, device=xyzrgb.device) % points
            xyzrgb = xyzrgb[:, :, indices]
        logits, embedding = self.student(xyzrgb, return_embedding=True)
        output = {'segmentation': logits[:, :, :points]}
        if self.training and hasattr(self, 'normal_head'):
            output['normals'] = self.normal_head(embedding)
        return output


def losses(output, labels, targets, mask, weight):
    # Equivalent cross-entropy with a deterministic CUDA reduction on pinned Torch 2.4.
    log_probability = F.log_softmax(output['segmentation'], dim=1)
    semantic = -log_probability.gather(1, labels.unsqueeze(1)).mean()
    if 'normals' not in output:
        return semantic, semantic, None
    prediction = output['normals'].transpose(1, 2).reshape(-1, 3)
    geometry = normal_loss(prediction, targets.reshape(-1, 3), mask.reshape(-1))
    return semantic + weight * geometry, semantic, geometry


def load_semantic(path, expected_sha256, *, expected_arm=None, expected_lineage=None, expected_settings=None):
    """Verify a fixed-last checkpoint, remove only the configured normal head, and load strictly."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError('Fixed-last checkpoint digest differs')
    payload = torch.load(BytesIO(data), map_location='cpu', weights_only=True)
    if payload['format'] != FORMAT or payload['arm'] not in ARMS:
        raise ValueError('Unexpected course checkpoint format or arm')
    settings = Settings.parse(payload['settings'])
    if ((expected_arm is not None and payload['arm'] != expected_arm)
            or (expected_lineage is not None and payload['lineage'] != expected_lineage)
            or (expected_settings is not None and settings != expected_settings)):
        raise ValueError('Checkpoint does not match the sealed pair identity')
    if payload['epoch'] != settings.epochs or payload['checkpoint_rule'] != settings.checkpoint_rule:
        raise ValueError('Checkpoint is not the scheduled last epoch')
    widths = settings.normal_head_widths if payload['arm'] == 'normals' else None
    with torch.random.fork_rng(devices=[]):
        training_model = FineTuningModel(settings.dropout, widths)
        semantic = FineTuningModel(settings.dropout)
    state = dict(payload['model'])
    expected = training_model.state_dict()
    if set(state) != set(expected) or any(state[k].shape != expected[k].shape or state[k].dtype != expected[k].dtype
                                          for k in expected):
        raise ValueError('Checkpoint keys or tensor layout differ from the configured arm')
    removed = sorted(set(expected) - set(semantic.state_dict()))
    if any(not key.startswith('normal_head.') for key in removed):
        raise ValueError('Only training-only normal head keys can be removed')
    for key in removed:
        del state[key]
    semantic.load_state_dict(state, strict=True)
    return semantic.eval(), removed


def make_batch(blocks, rooms, epoch, start, stop, device):
    room_ids = [rooms[i % len(rooms)] for i in range(start, stop)]
    samples = [blocks.sample(room, epoch, i) for i, room in enumerate(room_ids, start)]
    features, labels, ids, targets = zip(*samples)
    xyzrgb = torch.as_tensor(np.stack(features), device=device).transpose(1, 2).contiguous()
    semantic = torch.as_tensor(np.stack(labels), dtype=torch.int64, device=device)
    normals = torch.as_tensor(np.stack([t['normals'] for t in targets]), device=device)
    mask = torch.as_tensor(np.stack([t['normal_valid'] for t in targets]), device=device)
    return xyzrgb, semantic, normals, mask, room_ids, ids


def tensor_digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def initialize_models(release, settings):
    models = {}
    for arm in ARMS:
        torch.manual_seed(settings.seed)
        widths = settings.normal_head_widths if arm == 'normals' else None
        model = FineTuningModel(settings.dropout, widths)
        loaded = load_encoder(model.student, BytesIO(release.encoder))
        if loaded['meta']['epoch'] != 100 or loaded['meta']['model_type'] != 'CachedDGCNNDistiller':
            raise ValueError('Encoder checkpoint metadata differs from the published release')
        models[arm] = model
    baseline, normals = (model.state_dict() for model in models.values())
    if not all(torch.equal(value, normals[key]) for key, value in baseline.items()):
        raise RuntimeError('The paired semantic parameters and buffers must start identically')
    return models


def train_arm(model, blocks, settings, device, output, arm, lineage, probe, *, stop=None, interval=100):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.epochs,
                                                          eta_min=settings.min_learning_rate)
    rooms = tuple(blocks.rooms)
    n_samples = len(rooms) * settings.samples_per_room
    progress = dict(epoch=0, next_sample=0, updates=0, history=[], current=None)
    saved = read_snapshot(output, arm, lineage)
    if saved:
        payload, state = saved
        model.load_state_dict(payload['model'], strict=True)
        progress = payload['progress']
        if state['status'] == 'complete':
            if (progress['epoch'] != settings.epochs or progress['next_sample'] != 0
                    or file_sha256(output / 'model_last.pth') != state['final_sha256']):
                raise ValueError('Completed arm checkpoint or schedule differs')
            return dict(epoch=settings.epochs, checkpoint_sha256=state['final_sha256'],
                        history=progress['history']), 0
        optimizer.load_state_dict(payload['optimizer'])
        schedule.load_state_dict(payload['scheduler'])
        restore_random_state(payload['rng'], device)

    invocation_updates = 0
    model.train()
    while progress['epoch'] < settings.epochs:
        epoch = progress['epoch']
        if progress['next_sample'] == 0:
            torch.manual_seed(settings.seed + epoch)
            progress['current'] = dict(epoch=epoch + 1, updates=0, point_rows=0, valid_normal_rows=0,
                                       segmentation_loss=0., normal_loss=0. if arm == 'normals' else None,
                                       learning_rate=optimizer.param_groups[0]['lr'], seconds=0.,
                                       sample_ids_sha256=sha256().hexdigest())
        stats = progress['current']
        start = progress['next_sample']
        end = min(start + settings.batch_size, n_samples)
        started = perf_counter()
        x, y, targets, mask, room_ids, ids = make_batch(blocks, rooms, epoch, start, end, device)
        sample_hash = sha256(bytes.fromhex(stats['sample_ids_sha256']))
        for room, sampled_ids in zip(room_ids, ids):
            sample_hash.update(room.encode() + b'\0' + sampled_ids.astype('<i8', copy=False).tobytes())
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        total, semantic, geometry = losses(prediction, y, targets, mask, settings.normal_loss_weight)
        if not torch.isfinite(total):
            raise RuntimeError(f'Nonfinite objective in {arm}, epoch {epoch + 1}')
        if probe is not None and epoch == 0 and start == 0:
            probe(arm, model, prediction, geometry)
        total.backward()
        optimizer.step()
        stats['updates'] += 1
        stats['point_rows'] += y.numel()
        stats['segmentation_loss'] += semantic.item() * y.numel()
        if geometry is not None:
            valid_rows = int(mask.sum())
            stats['normal_loss'] += geometry.item() * valid_rows
            stats['valid_normal_rows'] += valid_rows
        stats['sample_ids_sha256'] = sample_hash.hexdigest()
        stats['seconds'] += perf_counter() - started
        invocation_updates += 1
        progress['updates'] += 1
        progress['next_sample'] = end
        epoch_end = end == n_samples
        if epoch_end:
            stats['segmentation_loss'] /= stats['point_rows']
            if stats['normal_loss'] is not None:
                stats['normal_loss'] /= max(stats['valid_normal_rows'], 1)
            progress['history'].append(stats)
            progress.update(epoch=epoch + 1, next_sample=0, current=None)
            schedule.step()
        stopping = stop is not None and invocation_updates >= stop
        if epoch_end or stopping or progress['updates'] % interval == 0:
            snapshot(output, arm, lineage, progress, model, optimizer, schedule, device)
            atomic_write(output / 'epochs.jsonl', lambda f: f.writelines(
                json.dumps(row) + '\n' for row in progress['history']))
        if stopping:
            return None, invocation_updates

    # A confirmed completed snapshot can recreate the last weights if interrupted during finalization.
    checkpoint = output / 'model_last.pth'
    payload = dict(format=FORMAT, arm=arm, epoch=settings.epochs, checkpoint_rule=settings.checkpoint_rule,
                   settings=asdict(settings), lineage=lineage, model=model.cpu().state_dict())
    atomic_write(checkpoint, lambda f: torch.save(payload, f), binary=True)
    pointer = output / 'state.json'
    state = json.loads(pointer.read_text())
    final_digest = file_sha256(checkpoint)
    write_json(pointer, dict(state, status='complete', final_sha256=final_digest))
    return dict(epoch=settings.epochs, checkpoint_sha256=final_digest, history=progress['history']), invocation_updates


def run_pair(release, blocks, settings, settings_sha256, device, output, *, fixture_probe=None,
             resume=False, stop_after_updates=None, snapshot_interval=100):
    rooms = tuple(blocks.rooms)
    scope = 'fixture' if fixture_probe is not None else 'released_training'
    if scope == 'released_training' and rooms != tuple(release.train_records):
        raise ValueError('Training must use the full released 51-room order')
    if ((stop_after_updates is not None and stop_after_updates < 1) or snapshot_interval < 1):
        raise ValueError('Checkpoint and interruption intervals must be positive')
    modules = ['finetuning_data.py', 'surface_normal_finetuning.py', 'paired_run_state.py']
    if fixture_probe is not None:
        modules.append('paired_finetuning_smoke.py')
    geometry_hash = sha256(json.dumps({room: cache.metadata['artifact_sha256']
                                       for room, cache in blocks.targets.items()}, sort_keys=True).encode()).hexdigest()
    lineage = dict(release=release.identity, settings_sha256=settings_sha256, scope=scope,
                   training_room_sha256=room_hash(rooms), training_rooms=len(rooms), geometry_sha256=geometry_hash,
                   code_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                   module_sha256={name: file_sha256(Path(__file__).with_name(name)) for name in modules},
                   device=str(device), torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        identity = output / 'run_identity.json'
        if resume:
            if json.loads(identity.read_text()) != lineage:
                raise ValueError('Run code, settings, geometry or device differs from the saved run')
            if (output / 'receipt.json').exists():
                raise ValueError('Both training arms already completed')
        else:
            write_json(identity, lineage)
        return _train_pair_locked(release, blocks, settings, device, output, lineage, fixture_probe,
                                  stop_after_updates, snapshot_interval)


def _train_pair_locked(release, blocks, settings, device, output, lineage, fixture_probe, stop, interval):
    models = initialize_models(release, settings)
    rooms = tuple(blocks.rooms)
    xyzrgb = make_batch(blocks, rooms, 0, 0, min(len(rooms), settings.batch_size), device)[0]
    start_digests = []
    for model in models.values():
        with torch.inference_mode():
            start_digests.append(tensor_digest(model.to(device).eval()(xyzrgb)['segmentation']))
        model.cpu()
    if len(set(start_digests)) != 1:
        raise RuntimeError('Paired starting semantic logits differ')
    results = {}
    for arm, model in models.items():
        directory = output / arm
        directory.mkdir(exist_ok=True)
        result, used = train_arm(model, blocks, settings, device, directory, arm, lineage, fixture_probe,
                                 stop=stop, interval=interval)
        if result is None:
            return dict(status='paused', arm=arm, lineage=lineage)
        if stop is not None:
            stop -= used
        semantic, removed = load_semantic(directory / 'model_last.pth', result['checkpoint_sha256'],
                                         expected_arm=arm, expected_lineage=lineage, expected_settings=settings)
        with torch.inference_mode():
            full = model.to(device).eval()(xyzrgb)
            stripped = semantic.to(device)(xyzrgb)
            if set(stripped) != {'segmentation'} or not torch.equal(full['segmentation'], stripped['segmentation']):
                raise RuntimeError(f'Strict semantic reload differs in {arm}')
        model.cpu()
        result.update(removed_normal_head_keys=removed, semantic_reload_verified=True)
        results[arm] = result
    baseline, normals = (result['history'] for result in results.values())
    if [row['sample_ids_sha256'] for row in baseline] != [row['sample_ids_sha256'] for row in normals]:
        raise RuntimeError('Paired room IDs and original point IDs differ')
    receipt = dict(status='complete', checkpoint_rule=settings.checkpoint_rule, settings=asdict(settings), lineage=lineage,
                   device=str(device), torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
                   initial_semantic_logits_sha256=start_digests[0], paired_point_ids=True, area5_access=False,
                   arms=results)
    write_json(output / 'receipt.json', receipt)
    return receipt


write_receipt = write_json


def publish_preparation(destination, action):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix='.finetuning-prepare-', dir=destination.parent) as temporary:
        staged = Path(temporary) / 'output'
        staged.mkdir()
        action(staged)
        staged.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Use a local ZIP instead of the pinned local Git object')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('release')
    for command in ('check-room', 'prepare'):
        command_parser = commands.add_parser(command)
        command_parser.add_argument('--raw-root', required=True, type=Path)
        if command == 'check-room':
            command_parser.add_argument('--room', required=True)
        else:
            command_parser.add_argument('--output', required=True, type=Path)
    for command in ('geometry', 'preflight', 'train'):
        command_parser = commands.add_parser(command)
        command_parser.add_argument('--prepared', required=True, type=Path)
        command_parser.add_argument('--settings', required=True, type=Path)
        command_parser.add_argument('--approved-settings-sha256', required=True)
        if command in ('preflight', 'train'):
            command_parser.add_argument('--geometry', required=True, type=Path)
        if command in ('geometry', 'train'):
            command_parser.add_argument('--output', required=True, type=Path)
        if command == 'train':
            command_parser.add_argument('--device', required=True, choices=('cpu', 'cuda'))
            command_parser.add_argument('--execute', action='store_true', required=True)
            command_parser.add_argument('--resume', action='store_true')
            command_parser.add_argument('--stop-after-updates', type=int, help='Pause after this many new optimizer updates')
            command_parser.add_argument('--checkpoint-every-updates', type=int, default=100)
    smoke = commands.add_parser('smoke')
    smoke.add_argument('--output', required=True, type=Path)
    smoke.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    args = parser.parse_args(argv)
    release = load_release(args.bundle)
    if args.command == 'release':
        result = dict(release.identity, training_room_ids=list(release.train_records))
    elif args.command == 'check-room':
        with tempfile.TemporaryDirectory(prefix='pix2point-training-room-') as temporary:
            metadata = prepare_training_room(args.raw_root.resolve(), Path(temporary), args.room, release.train_records)
        result = dict(room_id=args.room, points=metadata['num_points'], release_array_hashes_match=True, area5_access=False)
    elif args.command == 'prepare':
        raw = args.raw_root.resolve()
        output = args.output.resolve()
        if output == raw or raw in output.parents or output in raw.parents:
            raise ValueError('Prepared output must be separate from the raw input tree')

        def prepare(output):
            for room in release.train_records:
                prepare_training_room(raw, output, room, release.train_records)
        publish_preparation(output, prepare)
        result = dict(release.identity, prepared_rooms=len(release.train_records))
    elif args.command == 'smoke':
        from .paired_finetuning_smoke import smoke_pair
        result = smoke_pair(release, args.output.resolve(), args.device)
    else:
        settings = approved_settings(args.settings, args.approved_settings_sha256)
        source = args.prepared.resolve()
        if args.command == 'geometry':
            publish_preparation(args.output.resolve(), lambda output: build_geometry(
                source, output, release.train_records, settings.normal_settings))
            result = dict(geometry_rooms=len(release.train_records), area5_access=False)
        else:
            blocks = TrainingBlocks(source, args.geometry.resolve(), release.train_records, settings)
            if args.command == 'preflight':
                initialize_models(release, settings)
                result = dict(release.identity, status='pass', area5_access=False,
                              geometry_rooms=len(blocks.targets), valid_normal_points=sum(
                                  c.metadata['valid_points'] for c in blocks.targets.values()),
                              settings_sha256=args.approved_settings_sha256)
            else:
                if args.device == 'cuda':
                    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
                torch.use_deterministic_algorithms(True)
                result = run_pair(release, blocks, settings, args.approved_settings_sha256, torch.device(args.device),
                                  args.output.resolve(), resume=args.resume, stop_after_updates=args.stop_after_updates,
                                  snapshot_interval=args.checkpoint_every_updates)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
