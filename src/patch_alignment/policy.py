"""Unchanged policy helpers from minki/patch-alignment src/distillation/p2.py.
Original file SHA256: de6dacd90bad04bdd8de1b86ade856a06274536abb1b0f83541da589d234ba09
"""
import numpy as np
CENTER_RADIUS=2 ** -0.5

def bilinear_support(row, col, grid: int):
    """Patch-center bilinear weights. Returns r0, c0, r1, c1 and four weights."""
    row = np.clip(np.asarray(row, np.float64), 0, np.nextafter(float(grid), 0.0))
    col = np.clip(np.asarray(col, np.float64), 0, np.nextafter(float(grid), 0.0))
    zeros = np.zeros(len(row), np.float64)
    if grid <= 1:
        z = np.zeros(len(row), np.int64)
        return z, z, z, z, np.ones(len(row)), zeros, zeros, zeros
    y = np.clip(row - 0.5, 0, grid - 1)
    x = np.clip(col - 0.5, 0, grid - 1)
    r0 = np.floor(y).astype(np.int64)
    c0 = np.floor(x).astype(np.int64)
    dr = np.where(r0 >= grid - 1, 0.0, y - r0)
    dc = np.where(c0 >= grid - 1, 0.0, x - c0)
    r0 = np.clip(r0, 0, grid - 1)
    c0 = np.clip(c0, 0, grid - 1)
    r1 = np.minimum(r0 + 1, grid - 1)
    c1 = np.minimum(c0 + 1, grid - 1)
    return r0, c0, r1, c1, (1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc

def patch_reliability(row, col, grid: int) -> np.ndarray:
    assigned_r = np.clip(np.floor(row), 0, grid - 1)
    assigned_c = np.clip(np.floor(col), 0, grid - 1)
    dist = np.hypot(np.asarray(row, np.float64) - (assigned_r + 0.5),
                    np.asarray(col, np.float64) - (assigned_c + 0.5))
    return np.clip(1.0 - dist / CENTER_RADIUS, 0, 1)

def view_reliability(residual, tolerance: float) -> np.ndarray:
    return np.clip(1.0 - np.abs(np.asarray(residual, np.float64)) / float(tolerance), 0, 1)

def selection_mask(point, view, cosine, policy: dict) -> np.ndarray:
    point = np.asarray(point)
    view = np.asarray(view)
    if policy["view_selection"] == "all" or len(point) == 0:
        return np.ones(len(point), dtype=bool)
    order = np.argsort(point, kind="mergesort")
    _, starts, counts = np.unique(point[order], return_index=True, return_counts=True)
    keep = np.zeros(len(point), dtype=bool)
    rng = np.random.default_rng(int(policy["selection_seed"]))
    max_views = policy["max_views"]
    tau = float(policy["consistency_min_cosine"])
    for start, count in zip(starts, counts):
        idx = order[int(start):int(start) + int(count)]
        if policy["view_selection"] == "random":
            take = min(int(max_views), int(count))
            chosen = idx if take == int(count) else idx[np.sort(rng.choice(int(count), size=take, replace=False))]
            keep[chosen] = True
            continue
        scores = np.asarray(cosine)[idx]
        passed = idx[scores >= tau]
        if len(passed) == 0:
            best = scores.max()
            cand = idx[scores == best]
            passed = np.asarray([cand[np.argmin(view[cand])]])
        if max_views is not None and len(passed) > int(max_views):
            rank = np.lexsort((view[passed], -np.asarray(cosine)[passed]))
            passed = passed[rank[:int(max_views)]]
        keep[passed] = True
    return keep
