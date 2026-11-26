"""Train and score only the two S3DIS PCA-neighborhood variants."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ditr_dgcnn.cache import sha256 as file_sha
from ditr_dgcnn.finetuning_data import TrainingBlocks, build_geometry, load_release, read_heldout_room
from ditr_dgcnn.finetuning_queue import queue_identity
from ditr_dgcnn.paired_run_state import run_lock, write_json
from ditr_dgcnn.score_paired_finetuning import SemanticFragments, score_rooms
from ditr_dgcnn.surface_normal_finetuning import (
    Settings, approved_settings, initialize_models, load_semantic, make_batch, train_arm,
)
from ditr_dgcnn.paired_finetuning_smoke import _fixture

KS = (16, 64)
ORIGINAL_PAIR_SHA = 'cf66a7e9109c96f9568c3540a4e6380084106731be6b73fce71e32f8f1943efe'
REFERENCE_MODULES = ('finetuning_data.py', 'surface_normal_finetuning.py', 'paired_run_state.py')


def variant_settings(reference, k):
    if k not in KS:
        raise ValueError('Only the two declared scales are allowed')
    return replace(reference, normal_settings=replace(reference.normal_settings, max_neighbors=k))


def checked_reference(path, release):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ORIGINAL_PAIR_SHA:
        raise ValueError('This is not the original sealed Area 5 training pair')
    pair = json.loads(raw)
    if pair['lineage']['release'] != release.identity:
        raise ValueError('Reference release mismatch')
    from ditr_dgcnn import surface_normal_finetuning as reference_module
    source = Path(reference_module.__file__).parent
    for module in REFERENCE_MODULES:
        if file_sha(source / module) != pair['lineage']['module_sha256'][module]:
            raise ValueError(f'Original training module has changed: {module}')
    return pair


def train(release, blocks, settings, digest, k, device, output, expected, *, stop=None, smoke=False):
    lineage = queue_identity(release, blocks, digest, device, 'fixture' if smoke else 'released_training')
    lineage.update(k=k, launcher_sha256=file_sha(Path(__file__)), original_pair_sha256=ORIGINAL_PAIR_SHA)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        identity, receipt_path = output / 'identity.json', output / 'receipt.json'
        if identity.exists():
            if json.loads(identity.read_text()) != lineage:
                raise ValueError('Resume identity mismatch')
        else:
            write_json(identity, lineage)
        if receipt_path.exists():
            return verify_variant(output, file_sha(receipt_path), release, settings, k, expected)[1]
        model = initialize_models(release, settings)['normals']
        result, _ = train_arm(model, blocks, settings, device, output, 'normals', lineage, None, stop=stop)
        if result is None:
            return dict(status='paused', k=k)
        ids = [row['sample_ids_sha256'] for row in result['history']]
        if expected is not None and ids != expected:
            raise ValueError('Actual samples differ from the original run')
        semantic, removed = load_semantic(output / 'model_last.pth', result['checkpoint_sha256'],
                                          expected_arm='normals', expected_lineage=lineage, expected_settings=settings)
        x = make_batch(blocks, tuple(blocks.rooms), 0, 0, 1, device)[0]
        with torch.inference_mode():
            if not torch.equal(model.to(device).eval()(x)['segmentation'], semantic.to(device)(x)['segmentation']):
                raise ValueError('Stripping the normal head changed the semantic logits')
        receipt = dict(status='complete', area5_access=False, k=k, settings=asdict(settings), lineage=lineage,
                       removed_normal_head_keys=removed, **result)
        write_json(receipt_path, receipt)
        return receipt


def verify_variant(path, digest, release, settings, k, expected):
    raw = (path / 'receipt.json').read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Unapproved receipt')
    r = json.loads(raw)
    lineage = r['lineage']
    if (r['status'] != 'complete' or r['area5_access'] is not False or r['k'] != k
            or lineage['k'] != k or lineage['release'] != release.identity
            or lineage['original_pair_sha256'] != ORIGINAL_PAIR_SHA
            or lineage['launcher_sha256'] != file_sha(Path(__file__))
            or Settings.parse(r['settings']) != settings):
        raise ValueError('Variant identity mismatch')
    rows = [json.loads(x) for x in (path / 'epochs.jsonl').read_text().splitlines()]
    if (rows != r['history'] or len(rows) != settings.epochs
            or (expected is not None and [x['sample_ids_sha256'] for x in rows] != expected)):
        raise ValueError('Variant history mismatch')
    semantic, _ = load_semantic(path / 'model_last.pth', r['checkpoint_sha256'],
                                expected_arm='normals', expected_lineage=lineage, expected_settings=settings)
    return semantic, r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    commands = p.add_subparsers(dest='command', required=True)
    for name in ('train', 'score'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--reference-pair', type=Path, required=True)
        cmd.add_argument('--output', type=Path, required=True)
    t, s = (commands.choices[n] for n in ('train', 'score'))
    t.add_argument('--k', type=int, choices=KS, required=True)
    t.add_argument('--prepared', type=Path, required=True)
    t.add_argument('--geometry', type=Path, required=True)
    t.add_argument('--settings', type=Path, required=True)
    t.add_argument('--settings-sha', required=True)
    t.add_argument('--pause-after', type=int)
    s.add_argument('--prepared-area5', type=Path, required=True)
    s.add_argument('--confirm-area5', action='store_true', required=True)
    for k in KS:
        s.add_argument(f'--k{k}', type=Path, required=True)
        s.add_argument(f'--seal{k}', required=True)
    smoke = commands.add_parser('smoke')
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rel = load_release(args.bundle)
    if args.command == 'smoke':
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = json.loads((Path(__file__).resolve().parents[1] / 'configs/final/surface_normal_finetuning.json').read_text())
            doc.update(epochs=2, samples_per_room=1, batch_size=2, points_per_block=32)
            base = Settings.parse(doc)
            records = _fixture(root)
            for k in KS:
                settings = variant_settings(base, k)
                geometry = root / f'geometry-{k}'
                build_geometry(root/'source', geometry, records, settings.normal_settings)
                blocks = TrainingBlocks(root/'source', geometry, records, settings)
                out = root / f'k{k}'
                digest = sha256(json.dumps(asdict(settings), sort_keys=True).encode()).hexdigest()
                assert train(rel, blocks, settings, digest, k, device, out, None, stop=1, smoke=True)['status'] == 'paused'
                end = train(rel, blocks, settings, digest, k, device, out, None, smoke=True)
                assert end['status'] == 'complete' and len(end['history']) == 2
                verify_variant(out, file_sha(out/'receipt.json'), rel, settings, k, None)
                print(f'K={k}: pause, resume, two epochs and semantic reload verified')
        return
    pair = checked_reference(args.reference_pair, rel)
    base = Settings.parse(pair['settings'])
    expected = [x['sample_ids_sha256'] for x in pair['arms']['normals']['history']]
    if args.command == 'train':
        settings = approved_settings(args.settings, args.settings_sha)
        if settings != variant_settings(base, args.k):
            raise ValueError('Only K may differ from the original settings')
        if args.pause_after is not None and args.pause_after < 1:
            raise ValueError('Pause interval must be positive')
        blocks = TrainingBlocks(args.prepared, args.geometry, rel.train_records, settings)
        assert len(blocks.rooms) == 51 and tuple(blocks.rooms) == tuple(rel.train_records)
        print(train(rel, blocks, settings, args.settings_sha, args.k, device, args.output,
                    expected, stop=args.pause_after)['status'])
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        models = {}
        seals = {}
        for name, k in zip(('baseline', 'normals'), KS):
            seal = getattr(args, f'seal{k}')
            model, receipt = verify_variant(getattr(args, f'k{k}'), seal, rel,
                                            variant_settings(base, k), k, expected)
            if receipt['lineage']['scope'] != 'released_training':
                raise ValueError('Cannot score a fixture on Area 5')
            seals[k] = seal
            models[name] = SemanticFragments(model).to(device).eval()
        rooms = ((r, read_heldout_room(args.prepared_area5, r, rel.heldout_records)) for r in rel.heldout_records)
        result = score_rooms(models, rooms, base)
        assert len(result['rooms']) == 68 and sum(r['original_points'] for r in result['rooms']) == 78649818
        result['arms'] = dict(zip(('k16','k64'),(result['arms']['baseline'],result['arms']['normals'])))
        result['delta_k64_minus_k16_miou_pp'] = result.pop('delta_miou_pp')
        result.update(role='exploratory_sealed_area5_normal_neighborhoods', reference_pair_sha256=ORIGINAL_PAIR_SHA,
                      variant_receipt_sha256=seals)
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')


if __name__ == '__main__':
    main()
