"""Bounded training-room coverage audit for the existing PCA defaults."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .finetuning_data import load_release, read_training_room
from .geometry import NormalSettings, estimate_normals
from .splits import CLASS_NAMES


def audit(prepared, release):
    settings = NormalSettings()
    n_query = 128
    started = perf_counter()
    rooms = []
    totals = np.zeros((13, 5), np.int64)
    for room_id in release.train_records:
        room = read_training_room(prepared, room_id, release.train_records)
        ids = np.linspace(0, len(room.xyz) - 1, min(n_query, len(room.xyz)), dtype=np.int64)
        axes, valid, reason = estimate_normals(room.xyz, settings, query_ids=ids)
        if not np.isfinite(axes).all() or not np.allclose(np.linalg.norm(axes[valid], axis=1), 1):
            raise RuntimeError(f'Invalid PCA axes on fixed audit rows: {room_id}')
        breakdown = np.bincount(5 * room.labels[ids] + reason, minlength=65).reshape(13, 5)
        totals += breakdown
        rooms.append(dict(room_id=room_id, requested=len(ids), valid=int(valid.sum()),
                          reason_counts=breakdown.sum(0).tolist(),
                          original_ids_sha256=sha256(ids.astype('<i8', copy=False).tobytes()).hexdigest()))
    return dict(scope='training_only_default_PCA_audit', release=release.identity, settings=asdict(settings),
                sampling='128 evenly spaced original rows per labeled room', rooms=rooms,
                requested=int(totals.sum()), valid=int(totals[:, 0].sum()),
                reason_counts=totals.sum(0).tolist(),
                by_class={name: dict(requested=int(row.sum()), valid=int(row[0]), reason_counts=row.tolist())
                          for name, row in zip(CLASS_NAMES, totals)}, wall_seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = audit(args.prepared.resolve(), load_release())
    with args.output.open('x') as output:
        json.dump(receipt, output, indent=2)
        output.write('\n')
    print({key: receipt[key] for key in ('requested', 'valid', 'reason_counts', 'wall_seconds')})


if __name__ == '__main__':
    main()
