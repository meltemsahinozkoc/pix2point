"""A semantic-only, random-initialization comparator for a completed pair."""
from hashlib import sha256
from io import BytesIO
import json

import torch

from .paired_run_state import run_lock, write_json
from .surface_normal_finetuning import FineTuningModel, FORMAT, Settings, initialize_models, train_arm


def initialization(release, settings):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings.seed)
        scratch = FineTuningModel(settings.dropout)
        baseline = initialize_models(release, settings)['baseline']
    states = scratch.state_dict()
    before = baseline.state_dict()
    if (not any(not torch.equal(v, before[k]) for k, v in states.items() if k.startswith('student.encoder.'))
            or not all(torch.equal(v, before[k]) for k, v in states.items() if not k.startswith('student.encoder.'))):
        raise ValueError('Scratch must change only the starting encoder weights and buffers')
    return scratch


def scratch_lineage(pair, pair_digest):
    return dict(pair['lineage'], initialization='seeded_random_encoder', paired_receipt_sha256=pair_digest)


def load_scratch(path, digest, settings, lineage):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Scratch checkpoint digest differs')
    payload = torch.load(BytesIO(raw), weights_only=True, map_location='cpu')
    if (payload['format'] != FORMAT or payload['arm'] != 'scratch' or payload['lineage'] != lineage
            or Settings.parse(payload['settings']) != settings or payload['epoch'] != settings.epochs
            or payload['checkpoint_rule'] != settings.checkpoint_rule):
        raise ValueError('Scratch checkpoint does not match the fixed schedule or comparison identity')
    with torch.random.fork_rng(devices=[]):
        model = FineTuningModel(settings.dropout)
    expected = model.state_dict()
    if any(tensor.dtype != expected[key].dtype for key, tensor in payload['model'].items() if key in expected):
        raise ValueError('Scratch checkpoint tensor dtype differs')
    model.load_state_dict(payload['model'], strict=True)
    return model.eval()


def matched_history(scratch, baseline):
    controls = ('epoch', 'updates', 'point_rows', 'sample_ids_sha256', 'learning_rate')
    if (len(scratch) != len(baseline)
            or any(a[k] != b[k] for a, b in zip(scratch, baseline) for k in controls)
            or any(row['normal_loss'] is not None or row['valid_normal_rows'] != 0 for row in scratch)):
        raise ValueError('Scratch does not match the paired training budget, sampling, or objective')


def verified_scratch(directory, pair, pair_digest, settings, *, expected_digest=None):
    raw = (directory / 'receipt.json').read_bytes()
    if expected_digest is not None and sha256(raw).hexdigest() != expected_digest:
        raise ValueError('Scratch receipt differs from the sealed queue')
    receipt = json.loads(raw)
    lineage = scratch_lineage(pair, pair_digest)
    if (receipt['status'] != 'complete' or receipt['lineage'] != lineage or receipt['arm'] != 'scratch'
            or receipt['epoch'] != settings.epochs or receipt['semantic_reload_verified'] is not True):
        raise ValueError('Invalid completed scratch receipt')
    matched_history(receipt['history'], pair['arms']['baseline']['history'])
    model = load_scratch(directory / 'model_last.pth', receipt['checkpoint_sha256'], settings, lineage)
    return model, receipt


def run_scratch(release, blocks, settings, device, directory, pair, pair_digest, *, stop, interval):
    directory.mkdir(exist_ok=True)
    with run_lock(directory):
        if (directory / 'receipt.json').exists():
            return verified_scratch(directory, pair, pair_digest, settings)[1]
        lineage = scratch_lineage(pair, pair_digest)
        model = initialization(release, settings)
        result, _ = train_arm(model, blocks, settings, device, directory, 'scratch', lineage, None,
                              stop=stop, interval=interval)
        if result is None:
            return None
        matched_history(result['history'], pair['arms']['baseline']['history'])
        reloaded = load_scratch(directory / 'model_last.pth', result['checkpoint_sha256'], settings, lineage)
        reloaded_state = reloaded.state_dict()
        if any(not torch.equal(value, reloaded_state[key]) for key, value in model.cpu().state_dict().items()):
            raise RuntimeError('Scratch semantic reload differs')
        receipt = dict(result, status='complete', arm='scratch', lineage=lineage, semantic_reload_verified=True)
        write_json(directory / 'receipt.json', receipt)
        return receipt
