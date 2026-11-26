"""Seal and score one full-label K32 normals-assisted Pix2Point run."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from prepare_full_label_normals import SETTINGS_SHA, load_full_release
from run_normal_scale_ablation import checked_reference, train, verify_variant
from ditr_dgcnn.cache import sha256
from ditr_dgcnn.finetuning_data import TrainingBlocks, build_geometry, load_release, read_heldout_room
from ditr_dgcnn.paired_finetuning_smoke import _fixture
from ditr_dgcnn.paired_run_state import write_json
from ditr_dgcnn.score_paired_finetuning import (
    SemanticFragments, metrics, confusion_matrix, infer_room, room_sample,
)
from ditr_dgcnn.surface_normal_finetuning import Settings, approved_settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('smoke')
    training, scoring = sub.add_parser('train'), sub.add_parser('score')
    for op in (training, scoring):
        op.add_argument('--settings', required=True, type=Path)
        op.add_argument('--reference-pair', required=True, type=Path)
        op.add_argument('--run', required=True, type=Path)
    training.add_argument('--cache', required=True, type=Path)
    training.add_argument('--cache-sha', required=True)
    training.add_argument('--pause-after', type=int)
    scoring.add_argument('--seal', required=True)
    scoring.add_argument('--prepared-area5', required=True, type=Path)
    scoring.add_argument('--score', required=True, type=Path)
    scoring.add_argument('--confirm-area5', action='store_true', required=True)
    a = p.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    device = torch.device(a.device)
    original = load_release(a.bundle)
    release = load_full_release(a.bundle)
    if a.command == 'smoke':
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = json.loads((Path(__file__).resolve().parents[1] / 'configs/final/surface_normal_finetuning.json').read_text())
            doc.update(epochs=2, samples_per_room=1, batch_size=2, points_per_block=32)
            settings = Settings.parse(doc)
            records = _fixture(root)
            build_geometry(root/'source', root/'geometry', records, settings.normal_settings)
            blocks = TrainingBlocks(root/'source', root/'geometry', records, settings)
            args = (release, blocks, settings, 'synthetic', 32, device, root/'run', None)
            assert train(*args, stop=1, smoke=True)['status'] == 'paused'
            r = train(*args, smoke=True)
            assert r['status'] == 'complete' and len(r['history']) == 2
            print('Verified K32 pause, resume, and semantic reload')
        return
    reference = checked_reference(a.reference_pair, original)
    settings = approved_settings(a.settings, SETTINGS_SHA)
    if settings != Settings.parse(reference['settings']) or settings.normal_settings.max_neighbors != 32:
        raise ValueError('Approved 25% training settings must be unchanged')
    if a.command == 'train':
        cache = a.cache/'cache-receipt.json'
        if sha256(cache) != a.cache_sha:
            raise ValueError('Cache receipt digest mismatch')
        receipt = json.loads(cache.read_text())
        if (receipt['release'] != release.identity or receipt['settings_sha256'] != SETTINGS_SHA
                or receipt['area5_access'] is not False or receipt['status'] != 'verified'
                or receipt['geometry_rooms'] != 204 or receipt['points'] != 194827424
                or set(receipt['room_metadata_sha256']) != set(release.train_records)):
            raise ValueError('Unverified full-label cache')
        for room, digest in receipt['room_metadata_sha256'].items():
            if sha256(a.cache/'geometry'/room/'metadata.json') != digest:
                raise ValueError(f'Cache metadata digest mismatch: {room}')
        blocks = TrainingBlocks(a.cache/'source', a.cache/'geometry', release.train_records, settings)
        r = train(release, blocks, settings, SETTINGS_SHA, 32, device, a.run, None, stop=a.pause_after)
        print(r['status'])
        return
    if a.score.exists():
        raise FileExistsError(a.score)
    semantic, receipt = verify_variant(a.run, a.seal, release, settings, 32, None)
    if (receipt['lineage']['scope'] != 'released_training' or receipt['lineage']['training_rooms'] != 204
            or [r['updates'] for r in receipt['history']] != [510] * 70):
        raise ValueError('Checkpoint does not represent the complete fixed 204-room run')
    model = SemanticFragments(semantic).to(device).eval()
    table = np.zeros((13,13), dtype=np.int64)
    rows = []
    for name in release.heldout_records:
        room = read_heldout_room(a.prepared_area5, name, release.heldout_records)
        sample = room_sample(room, name, settings)
        table += confusion_matrix(sample['segment'], infer_room(model, sample))
        rows.append({'room_id':name, 'original_points':len(room.xyz)})
    if len(rows) != 68 or sum(r['original_points'] for r in rows) != 78649818 or table.sum() != 78649818:
        raise ValueError('Held-out point coverage mismatch')
    write_json(a.score, {'role':'exploratory_area5_full_label_normals', 'receipt_sha256':a.seal,
                         'rooms':rows, 'normals':metrics(table), 'label_percent':100, 'k':32})


if __name__ == '__main__':
    main()
