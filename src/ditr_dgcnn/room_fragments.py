"""Shared original-row spatial fragments for pointwise semantic inference."""
import hashlib
import json

import numpy as np


def room_fragments(room, room_id, selected, block_size, max_points, seed):
    if (not np.isfinite(block_size) or block_size <= 0 or type(max_points) is not int or max_points < 1
            or selected.ndim != 1 or not len(selected) or selected.dtype.kind not in 'iu'
            or np.any(selected < 0) or np.any(selected >= len(room.xyz))):
        raise ValueError('Invalid room fragment geometry or point IDs')
    minimum = room.xyz.min(0)
    maximum_xy = room.xyz[:, :2].max(0)
    cells = np.floor((room.xyz[selected, :2] - minimum[:2]) / block_size).astype(np.int64)
    order = np.lexsort((selected, cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_cells, axis=0), axis=1)) + 1, len(order)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        cell = sorted_cells[start]
        center = minimum[:2] + (cell + .5) * block_size
        low, high = minimum[:2] + block_size / 2, maximum_xy - block_size / 2
        center = np.where(high >= low, np.clip(center, low, high), (minimum[:2] + maximum_xy) / 2)
        origin = np.array([*center, minimum[2]])
        key = json.dumps([room_id, int(cell[0]), int(cell[1]), seed]).encode()
        cell_seed = int.from_bytes(hashlib.sha256(key).digest()[:16], 'little')
        positions = order[start:stop].copy()
        np.random.default_rng(cell_seed).shuffle(positions)
        for offset in range(0, len(positions), max_points):
            index = positions[offset:offset + max_points]
            ids = selected[index]
            features = np.hstack((room.xyz[ids] - origin, room.rgb[ids] / 255.)).astype(np.float32)
            yield features, index, ids
