"""Follow-up distillation objectives on the unchanged cached DGCNN pipeline.

relation  Structured KD (Liu et al., CVPR 2019 / TPAMI, eq. 2): mean over all node
          pairs of (cos(s_i,s_j) - cos(t_i,t_j))^2 on a fully connected graph
          (their best connection range), nodes = valid points of one block,
          sharing the point-wise loss weight (lambda_1 shared by l_pi and l_pa).
region    SLidR (valeoai/SLidR loss_superpixels_average + NCELoss): per-superpixel
          mean of L2-normalized point features vs the mean of normalized pixel
          features, logits k q^T / tau (tau = 0.07), every other superpixel in
          the batch is a negative, superpixels without points dropped.

point_weight=1 with both other weights at zero computes exactly the baseline loss.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pointcept.datasets.builder import DATASETS
from pointcept.models.builder import MODELS

from .cache import sha256
from .data import CachedS3DISBlocks
from .model import CachedDGCNNDistiller, _batch_input

_REGION_ARRAYS = ("view_ptr", "obs_point", "obs_region", "region_view", "region_features", "view_bbox")


@DATASETS.register_module()
class FollowupS3DISBlocks(CachedS3DISBlocks):
    """Baseline block sampling; optionally attaches one view's superpixels.

    The region view is chosen with a generator seeded from the block itself,
    so the sampled blocks are the same as the baseline run's.
    """

    def __init__(self, *args, region_root=None, region_min_points=1, region_view_trials=8, **kwargs):
        super().__init__(*args, **kwargs)
        if region_root is not None and self.phase != "distill":
            raise ValueError("Region supervision is only used for distillation")
        self.region_root = None if region_root is None else Path(region_root)
        self.region_min_points = int(region_min_points)
        self.region_view_trials = int(region_view_trials)
        self.room_number = {room: i for i, room in enumerate(sorted(self.room_ids))}
        self._regions, self._region_pid = {}, None
        if self.region_root is not None:
            missing = [room for room in self.room_ids if not (self.region_root / room / "verification.json").is_file()]
            if missing:
                raise FileNotFoundError(f"Region caches missing for {len(missing)} rooms, e.g. {missing[0]}")

    def __getstate__(self):
        state = super().__getstate__()
        state.update(_regions={}, _region_pid=None)
        return state

    def _region_data(self, room_id):
        if self._region_pid != os.getpid():
            self._regions, self._region_pid = {}, os.getpid()
        if room_id not in self._regions:
            root = self.region_root / room_id
            proof = json.loads((root / "verification.json").read_text())
            if proof.get("status") != "PASS" or proof.get("metadata_sha256") != sha256(root / "metadata.json"):
                raise ValueError(f"Unverified region cache: {room_id}")
            meta = json.loads((root / "metadata.json").read_text())
            if meta.get("room_id") != room_id:
                raise ValueError(f"Region cache room differs: {room_id}")
            arrays = {name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in _REGION_ARRAYS}
            arrays["view_ptr"] = np.asarray(arrays["view_ptr"])
            arrays["view_bbox"] = np.asarray(arrays["view_bbox"])
            self._regions[room_id] = arrays
        return self._regions[room_id]

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if self.region_root is None:
            return result
        room_id = result["room_id"]
        ids = result["point_ids"].numpy()
        data = self._region_data(room_id)
        room = self._get_room(room_id)
        xy = np.asarray(room.xyz[ids, :2], dtype=np.float64)
        lo, hi = xy.min(0), xy.max(0)
        box = data["view_bbox"]
        candidates = np.flatnonzero((box[:, 0] <= hi[0]) & (box[:, 2] >= lo[0]) & (box[:, 1] <= hi[1]) & (box[:, 3] >= lo[1]))
        unique = np.unique(ids)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 104729, int(index), int(unique.sum() % (2 ** 32))]))
        best = None
        for view in rng.permutation(candidates)[:self.region_view_trials]:
            start, stop = int(data["view_ptr"][view]), int(data["view_ptr"][view + 1])
            observed = np.asarray(data["obs_point"][start:stop])
            if len(observed) == 0:
                continue
            position = np.minimum(np.searchsorted(observed, unique), len(observed) - 1)
            hit = observed[position] == unique
            if best is None or hit.sum() > best[0]:
                best = (int(hit.sum()), int(view), start, position, hit)
        label = np.full(len(ids), -1, np.int64)
        keep = np.empty(0, np.int64)
        view = -1
        if best is not None and best[0] >= self.region_min_points:
            _, view, start, position, hit = best
            region_of_unique = np.full(len(unique), -1, np.int64)
            region_of_unique[hit] = np.asarray(data["obs_region"])[start + position[hit]]
            values, counts = np.unique(region_of_unique[region_of_unique >= 0], return_counts=True)
            keep = values[counts >= self.region_min_points]
            point_region = region_of_unique[np.searchsorted(unique, ids)]
            local = np.searchsorted(keep, point_region)
            inside = (point_region >= 0) & (local < len(keep))
            inside[inside] &= keep[local[inside]] == point_region[inside]
            label[inside] = local[inside]
        features = np.asarray(data["region_features"][keep], dtype=np.float32) if len(keep) else np.zeros((0, 384), np.float32)
        result.update(
            region_label=torch.from_numpy(label),
            region_features=torch.from_numpy(features),
            region_offset=torch.tensor([len(keep)], dtype=torch.int64),
            region_room=torch.full((len(keep),), self.room_number[room_id], dtype=torch.int64),
            region_view=torch.full((len(keep),), view, dtype=torch.int64),
            region_id=torch.from_numpy(keep.astype(np.int64)),
        )
        return result


def relation_loss(student, teacher, valid, samples, n):
    """Fully connected pair-wise distillation inside every block (SKD eq. 2)."""
    s = F.normalize(student.float(), dim=1).reshape(samples, n, -1)
    t = F.normalize(teacher.float(), dim=1).reshape(samples, n, -1)
    valid = valid.reshape(samples, n)
    terms, pairs = [], 0
    for b in range(samples):
        sv, tv = s[b, valid[b]], t[b, valid[b]]
        if len(sv) < 2:
            continue
        terms.append(((sv @ sv.T - tv @ tv.T) ** 2).mean())
        pairs += len(sv) ** 2
    if not terms:
        return student.sum() * 0.0, 0
    return torch.stack(terms).mean(), pairs


def region_loss(student, data, samples, n, temperature):
    """SLidR superpixel InfoNCE: k = mean normalized point features, q = DINO superpixel means."""
    label = data["region_label"]
    q = data["region_features"].float()
    total = q.shape[0]
    if total == 0 or not bool((label >= 0).any()):
        return student.sum() * 0.0, 0
    ends = data["region_offset"]
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    sample = torch.arange(len(label), device=label.device) // n
    point = label >= 0
    global_label = label[point] + starts[sample[point]]
    unit = F.normalize(student.float(), p=2, dim=1)
    k = torch.zeros((total, unit.shape[1]), device=unit.device).index_add_(0, global_label, unit[point])
    count = torch.bincount(global_label, minlength=total)
    keep = count > 0
    k = (k / (count[:, None] + 1e-6))[keep]
    q = q[keep]
    logits = k @ q.T / temperature
    target = torch.arange(len(k), device=logits.device)
    return F.cross_entropy(logits, target), int(len(k))


@MODELS.register_module()
class FollowupDGCNNDistiller(CachedDGCNNDistiller):
    def __init__(self, point_weight=1.0, relation_weight=0.0, region_weight=0.0, region_temperature=0.07, **kwargs):
        super().__init__(**kwargs)
        self.point_weight = float(point_weight)
        self.relation_weight, self.region_weight = float(relation_weight), float(region_weight)
        self.region_temperature = float(region_temperature)

    def forward(self, data):
        x, n = _batch_input(data, self.k, self.training)
        target, valid = data["teacher_features"], data["valid_mask"]
        if target.shape != (len(data["feat"]), 384) or valid.shape != (len(target),) or valid.dtype != torch.bool:
            raise ValueError("teacher_features must be (sumN,384), valid_mask must be (sumN,) bool")
        prediction = self.student(x)[:, :, :n].transpose(1, 2).reshape(-1, 384)
        count = valid.sum()
        if int(count) == 0:
            point = prediction.sum() * 0.0
        else:
            selected = target[valid].float()
            if not torch.isfinite(selected).all():
                raise ValueError("Valid teacher targets contain nonfinite values")
            point = self.criteria(prediction[valid].float(), selected)
        loss = self.point_weight * point
        output = {"point_loss": point.detach()}
        samples = len(prediction) // n
        if self.relation_weight > 0:
            relation, pairs = relation_loss(prediction, target, valid, samples, n)
            loss = loss + self.relation_weight * relation
            output.update(relation_loss=relation.detach(), relation_pairs=torch.tensor(float(pairs), device=loss.device))
        if self.region_weight > 0:
            region, rows = region_loss(prediction, data, samples, n, self.region_temperature)
            loss = loss + self.region_weight * region
            output.update(region_loss=region.detach(), region_rows=torch.tensor(float(rows), device=loss.device))
        output.update(loss=loss, valid_points=count.detach().float())
        return output
