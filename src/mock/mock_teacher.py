"""MOCK teacher targets for software testing only. Not DINOv2 features; never report results built on them.

Features are a fixed random nonlinear function of each point's height and colour (both visible to the
student after block normalisation), so a working pipeline can reduce the loss. The validity mask is a
seeded Bernoulli draw per point, standing in for camera visibility.
"""
from __future__ import annotations

import zlib

import numpy as np

from targets import RoomTargets

SOURCE = "mock"


def mock_room_targets(room, dim: int = 384, valid_fraction: float = 0.6, seed: int = 0) -> RoomTargets:
    """Deterministic mock targets for an `s3dis.Room` (same seed and room -> identical output)."""
    rng = np.random.default_rng([seed, zlib.crc32(f"{room.area}/{room.room}".encode())])
    valid = rng.random(len(room)) < valid_fraction
    idx = np.flatnonzero(valid)
    w = np.random.default_rng(seed).standard_normal((4, dim))   # shared across rooms
    z = room.xyz[idx, 2:3] - room.xyz[:, 2].min()
    inputs = np.hstack([z, room.rgb[idx] / 255.0])
    feats = np.sin(3.0 * (inputs - 0.5) @ w).astype(np.float32)
    return RoomTargets(room.area, room.room, idx, feats, len(room), SOURCE)
