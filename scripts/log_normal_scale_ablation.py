"""Publish sealed normal-scale epochs and held-out scalar scores to the existing Forge project."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import math

from ditr_dgcnn.log_paired_finetuning import scalar_rows
from ditr_dgcnn.tracking import destination, verify_existing_project
from run_normal_scale_ablation import (
    KS, ORIGINAL_PAIR_SHA, Settings, checked_reference, load_release, variant_settings, verify_variant,
)


def payloads(a):
    rel = load_release(a.bundle)
    pair = checked_reference(a.reference_pair, rel)
    base = Settings.parse(pair['settings'])
    expected = [x['sample_ids_sha256'] for x in pair['arms']['normals']['history']]
    scores = json.loads(a.metrics.read_text())
    if (scores['role'] != 'exploratory_sealed_area5_normal_neighborhoods'
            or scores['reference_pair_sha256'] != ORIGINAL_PAIR_SHA
            or set(scores['arms']) != {'k16', 'k64'} or len(scores['rooms']) != 68
            or sum(row['original_points'] for row in scores['rooms']) != 78649818):
        raise ValueError('Scoring manifest does not match the authorized evaluation')
    for k in KS:
        root = getattr(a, f'k{k}')
        seal = getattr(a, f'seal{k}')
        _, r = verify_variant(root, seal, rel, variant_settings(base, k), k, expected)
        if r['lineage']['scope'] != 'released_training' or scores['variant_receipt_sha256'][str(k)] != seal:
            raise ValueError('Tracking requires released training and matching scoring receipts')
        metrics = scores['arms'][f'k{k}']
        val = metrics['miou_13']
        if not math.isfinite(val) or not 0 <= val <= 1:
            raise ValueError('Invalid mIoU')
        summary = dict(area5_miou=val, area5_rooms=68, area5_points=78649818)
        config = dict(neighbors=k, radius_m=.15, seed=0, labeled_rooms=51, exploratory=True)
        rows = list(scalar_rows(json.dumps(row) for row in r['history']))
        yield k, config, rows, summary, sha256(f'pix2point-normal-scale-v1:{seal}'.encode()).hexdigest()[:24]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('bundle', 'reference-pair', 'metrics', 'k16', 'k64'):
        p.add_argument(f'--{field}', type=Path, required=field != 'bundle')
    for k in KS:
        p.add_argument(f'--seal{k}', required=True)
    p.add_argument('--publish', action='store_true')
    a = p.parse_args()
    payload = list(payloads(a))
    if not a.publish:
        for k, cfg, rows, summary, run_id in payload:
            print(json.dumps(dict(config=cfg, epochs=len(rows), summary=summary, id=run_id)))
        return
    import wandb
    target = destination()
    if target['entity'] != 'idl-team48':
        raise ValueError('Use the authorized IDL Team 48 project only')
    verify_existing_project(target)
    endpoint = dict(base_url=target['base_url'])
    api = wandb.Api(overrides=endpoint, timeout=15)
    project = f"{target['entity']}/{target['project']}"
    for k, cfg, rows, summary, run_id in payload:
        existing = list(api.runs(project, filters={'name': run_id}))
        if len(existing) > 1:
            raise ValueError('Duplicate W&B run identity')
        offset = 0
        if existing:
            remote = existing[0]
            if remote.id != run_id or any(remote.config.get(i) != v for i, v in cfg.items()):
                raise ValueError('Remote run identity differs')
            epochs = [row['epoch'] for row in remote.scan_history(keys=['epoch'])]
            if epochs != list(range(1, len(epochs)+1)) or len(epochs) > len(rows):
                raise ValueError('Remote epoch sequence differs from local history')
            offset = len(epochs)
        settings = wandb.Settings(console='off', disable_git=True, disable_code=True, disable_job_creation=True,
                                  _disable_machine_info=True, _disable_stats=True, _disable_meta=True,
                                  _save_requirements=False, host='pix2point', **endpoint)
        with wandb.init(entity=target['entity'], project=target['project'], id=run_id,
                        resume='must' if existing else 'never', group='pca-neighborhood-scale',
                        name=f'pca-k{k}', config=cfg, settings=settings, save_code=False) as run:
            if run.id != run_id or run.entity != target['entity'] or run.project != target['project']:
                raise ValueError('Unexpected W&B destination')
            for row in rows[offset:]:
                run.log(row, step=row['epoch'])
            run.summary.update(summary)
        api.flush()
        remote = api.run(f'{project}/{run_id}')
        epochs = [row['epoch'] for row in remote.scan_history(keys=['epoch'])]
        if epochs != list(range(1, len(rows)+1)) or not math.isclose(remote.summary['area5_miou'],
                                                                     summary['area5_miou'], rel_tol=1e-7):
            raise RuntimeError('W&B readback incomplete; retry without repeating training')
        print(f'K={k}: verified {len(epochs)} epochs and Area 5 mIoU on W&B')


if __name__ == '__main__':
    main()
