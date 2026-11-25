"""Score two previously sealed fixed-last checkpoints on the released holdout."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .evaluation import confusion_matrix, infer_room, metrics
from .finetuning_data import load_release, read_heldout_room
from .room_fragments import room_fragments
from .splits import room_hash
from .surface_normal_finetuning import ARMS, Settings, load_semantic


class SemanticFragments(nn.Module):
    """Adapt the raw XYZRGB model to the existing full-room coverage checker."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, fragment):
        features, ids = fragment['feat'], fragment['point_ids']
        if (features.dtype != torch.float32 or features.shape != (len(ids), 6) or len(ids) == 0
                or not torch.isfinite(features).all() or torch.any((features[:, 3:] < 0) | (features[:, 3:] > 1))):
            raise ValueError('Scoring requires finite XYZRGB and colors in [0, 1]')
        out = self.model(features.T.unsqueeze(0).contiguous())
        if set(out) != {'segmentation'} or out['segmentation'].shape != (1, 13, len(ids)):
            raise ValueError('Expected exactly one 13-class prediction per input row')
        return {'seg_logits': out['segmentation'][0].T}


def sealed_models(path, approved_digest, release, device):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != approved_digest:
        raise ValueError('Pair receipt does not match the independently approved digest')
    receipt = json.loads(raw)
    lineage = receipt['lineage']
    settings = Settings.parse(receipt['settings'])
    if (receipt['status'] != 'complete' or receipt['checkpoint_rule'] != 'fixed_last'
            or receipt['paired_point_ids'] is not True or receipt['area5_access'] is not False
            or lineage['scope'] != 'released_training' or lineage['release'] != release.identity
            or lineage['training_room_sha256'] != room_hash(release.train_records)
            or lineage['training_rooms'] != 51 or set(receipt['arms']) != set(ARMS)):
        raise ValueError('Scoring requires the completed released-training pair')
    samples = []
    models = {}
    blocks = 51 * settings.samples_per_room
    expected_updates = math.ceil(blocks / settings.batch_size)
    for arm in ARMS:
        row = receipt['arms'][arm]
        history = row['history']
        if (row['epoch'] != settings.epochs or row['semantic_reload_verified'] is not True
                or [e['epoch'] for e in history] != list(range(1, settings.epochs + 1))
                or any(e['updates'] != expected_updates or e['point_rows'] != blocks * settings.points_per_block
                       for e in history)):
            raise ValueError('Incomplete fixed-last arm history')
        samples.append([e['sample_ids_sha256'] for e in history])
        model, removed = load_semantic(path.parent / arm / 'model_last.pth', row['checkpoint_sha256'],
                                       expected_arm=arm, expected_lineage=lineage, expected_settings=settings)
        if removed != row['removed_normal_head_keys']:
            raise ValueError('Semantic head removal differs from the paired receipt')
        models[arm] = SemanticFragments(model).to(device).eval()
    if samples[0] != samples[1]:
        raise ValueError('Paired point sampling differs')
    return models, settings, receipt


def room_sample(room, room_id, settings):
    n = len(room.xyz)
    ids = np.arange(n, dtype=np.int64)
    labels = np.asarray(room.labels)
    if labels.shape != (n,) or labels.dtype != np.int64 or np.any((labels < 0) | (labels >= 13)):
        raise ValueError('Expected one original semantic class in 0–12 per point')
    fragments = (dict(feat=torch.from_numpy(features), point_ids=torch.from_numpy(rows))
                 for features, _, rows in room_fragments(room, room_id, ids, settings.block_size_m,
                                                         settings.points_per_block, settings.seed))
    return dict(smoke=False, coverage_fraction=1., original_num_points=n, original_point_ids=ids,
                segment=labels, fragment_list=fragments)


def score_rooms(models, rooms, settings):
    matrix = {arm: np.zeros((13, 13), dtype=np.int64) for arm in models}
    coverage = []
    for room_id, room in rooms:
        if any(row['room_id'] == room_id for row in coverage):
            raise ValueError('Duplicate room in scoring roster')
        coverage.append(dict(room_id=room_id, original_points=len(room.xyz)))
        for arm, model in models.items():
            sample = room_sample(room, room_id, settings)
            prediction = infer_room(model, sample)
            matrix[arm] += confusion_matrix(sample['segment'], prediction)
    expected = sum(row['original_points'] for row in coverage)
    if not expected or any(int(table.sum()) != expected for table in matrix.values()):
        raise ValueError('Every arm must score each original point exactly once')
    result = {arm: metrics(table) for arm, table in matrix.items()}
    return dict(rooms=coverage, arms=result,
                delta_miou_pp=100 * (result['normals']['miou_13'] - result['baseline']['miou_13']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--paired-receipt', required=True, type=Path)
    parser.add_argument('--approved-receipt-sha256', required=True)
    parser.add_argument('--prepared-area5', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--confirm-area5', required=True, action='store_true')
    args = parser.parse_args(argv)
    pair_directory = args.paired_receipt.resolve().parent
    if pair_directory.name == 'paired' and (pair_directory.parent / 'queue-identity.json').exists():
        raise ValueError('Use the queue scorer to verify all three fixed checkpoints before scoring')
    release = load_release(args.bundle)
    models, settings, receipt = sealed_models(args.paired_receipt, args.approved_receipt_sha256, release, args.device)
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.prepared_area5.resolve()
    rooms = ((room_id, read_heldout_room(root, room_id, release.heldout_records)) for room_id in release.heldout_records)
    result = score_rooms(models, rooms, settings)
    if len(result['rooms']) != 68:
        raise ValueError('The released benchmark requires all 68 Area 5 rooms')
    result.update(role='sealed_area5_final_score', paired_receipt_sha256=args.approved_receipt_sha256,
                  checkpoints={arm: row['checkpoint_sha256'] for arm, row in receipt['arms'].items()})
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
