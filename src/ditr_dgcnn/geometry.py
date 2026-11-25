"""XYZ-only PCA normals in original room-row order; no annotation inputs."""
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from .cache import sha256


@dataclass(frozen=True)
class NormalSettings:
    radius_m: float = 0.15
    max_neighbors: int = 32
    min_neighbors: int = 6
    min_second_eigenvalue: float = 1e-8
    max_smallest_to_second: float = 0.25
    chunk_points: int = 4096

    def __post_init__(self):
        if not np.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("radius_m must be positive and finite")
        if any(type(x) is not int for x in (self.min_neighbors, self.max_neighbors, self.chunk_points)):
            raise ValueError("Neighbor and chunk counts must be integers")
        if not 3 <= self.min_neighbors <= self.max_neighbors or self.chunk_points < 1:
            raise ValueError("Require 3 <= min_neighbors <= max_neighbors and positive chunk size")
        if not 0 < self.min_second_eigenvalue < float('inf') or not 0 < self.max_smallest_to_second < 1:
            raise ValueError("Invalid degeneracy thresholds")


def estimate_normals(xyz, settings=NormalSettings(), *, query_ids=None):
    """Fit exact full-room neighborhoods at all rows or a specified sequence of original row IDs."""
    from scipy.spatial import cKDTree
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be (N,3), in metres")
    finite = np.isfinite(xyz).all(1)
    ids = np.arange(len(xyz), dtype=np.int64) if query_ids is None else np.asarray(query_ids)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(xyz)):
        raise ValueError('Normal queries require valid original row IDs')
    normals = np.zeros((len(ids), 3), dtype=np.float32)
    # 0 valid, 1 nonfinite query, 2 insufficient unique support, 3 collinear, 4 ambiguous plane.
    reason = np.ones(len(ids), dtype=np.uint8)
    source = xyz[finite]
    valid_queries = np.flatnonzero(finite[ids])
    if len(source) and len(valid_queries):
        tree = cKDTree(source)
        for start in range(0, len(valid_queries), settings.chunk_points):
            positions = valid_queries[start:start + settings.chunk_points]
            distance, neighbors = tree.query(xyz[ids[positions]], k=settings.max_neighbors,
                                             distance_upper_bound=settings.radius_m, workers=1)
            for position, d, ix in zip(positions, distance, neighbors):
                support = np.unique(source[ix[np.isfinite(d)]], axis=0)
                reason[position] = 2
                if len(support) < settings.min_neighbors:
                    continue
                centered = support - support.mean(0)
                values, vectors = np.linalg.eigh(centered.T @ centered / len(support))
                reason[position] = 3
                if values[1] <= settings.min_second_eigenvalue:
                    continue
                reason[position] = 4
                if max(0., values[0]) / values[1] > settings.max_smallest_to_second:
                    continue
                normal = vectors[:, 0]
                normal *= 1 if normal[np.argmax(np.abs(normal))] >= 0 else -1
                normals[position] = normal
                reason[position] = 0
    return normals, reason == 0, reason


def prepare_geometry(source, destination, room_id, train_rooms, settings=NormalSettings()):
    if room_id not in train_rooms or room_id.startswith('Area_5/'):
        raise ValueError("Geometry pretraining sources must belong to declared non-Area-5 pretraining rooms")
    source, destination = Path(source), Path(destination)
    metadata = json.loads((source / 'metadata.json').read_text())
    if metadata['source']['room_id'] != room_id:
        raise ValueError("Geometry source room mismatch")
    digest = sha256(source / 'xyz.npy')
    if digest != metadata['cache_sha256']['xyz.npy']:
        raise ValueError("Geometry source hash mismatch")
    if destination.exists():
        GeometryCache(destination, source, room_id, settings)
        return destination
    xyz = np.load(source / 'xyz.npy', mmap_mode='r', allow_pickle=False)
    if xyz.shape != (metadata['num_points'], 3):
        raise ValueError("Geometry source shape mismatch")
    normals, valid, reason = estimate_normals(xyz, settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.normals-', dir=destination.parent))
    try:
        arrays = dict(normals=normals, valid=valid, reason=reason, point_ids=np.arange(len(xyz), dtype=np.int64))
        for name, value in arrays.items():
            np.save(temporary / (name + '.npy'), value, allow_pickle=False)
        import scipy
        result = dict(implementation=dict(numpy=np.__version__,scipy=scipy.__version__),method='xyz-pca-unoriented-v1', room_id=room_id, num_points=len(xyz),
            source_xyz_sha256=digest, settings=asdict(settings), coordinates='source XYZ metres; no rotation',
            valid_points=int(valid.sum()), reason_counts={str(i): int((reason == i).sum()) for i in range(5)},
            artifact_sha256={name+'.npy': sha256(temporary/(name+'.npy')) for name in arrays})
        (temporary/'metadata.json').write_text(json.dumps(result, indent=2)+'\n')
        if sha256(source/'xyz.npy') != digest:
            raise ValueError("Geometry source changed during preparation")
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


class GeometryCache:
    def __init__(self, root, source, room_id, settings=NormalSettings()):
        root, source = Path(root), Path(source)
        self.metadata = meta = json.loads((root/'metadata.json').read_text())
        if meta['method'] != 'xyz-pca-unoriented-v1' or meta['settings'] != asdict(settings):
            raise ValueError("Geometry method/settings mismatch")
        source_meta = json.loads((source/'metadata.json').read_text())
        if meta['room_id'] != room_id or source_meta['source']['room_id'] != room_id:
            raise ValueError("Geometry room identity mismatch")
        if meta['source_xyz_sha256'] != sha256(source/'xyz.npy') or meta['source_xyz_sha256'] != source_meta['cache_sha256']['xyz.npy']:
            raise ValueError("Geometry source hash mismatch")
        n = meta['num_points']
        if n != source_meta['num_points']:
            raise ValueError("Geometry point count mismatch")
        for name in ('normals', 'valid', 'point_ids', 'reason'):
            if sha256(root/(name+'.npy')) != meta['artifact_sha256'][name+'.npy']:
                raise ValueError("Geometry artifact hash mismatch")
            setattr(self, name, np.load(root/(name+'.npy'), mmap_mode='r', allow_pickle=False))
        if self.normals.shape != (n,3) or self.valid.shape != (n,) or self.valid.dtype != np.bool_:
            raise ValueError("Geometry array contract mismatch")
        if not np.array_equal(self.point_ids, np.arange(n)) or not np.array_equal(self.valid, self.reason == 0):
            raise ValueError("Geometry point identity or validity mismatch")
        for start in range(0,n,65536):
            normal = self.normals[start:start+65536][self.valid[start:start+65536]]
            if not np.isfinite(normal).all() or not np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-5):
                raise ValueError("Geometry valid normals must be finite unit vectors")
        if int(self.valid.sum()) != meta['valid_points']:
            raise ValueError("Geometry validity count mismatch")

    def gather(self, ids):
        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(self.valid)):
            raise ValueError("Invalid original point IDs")
        return dict(normals=np.array(self.normals[ids]), normal_valid=np.array(self.valid[ids]))
