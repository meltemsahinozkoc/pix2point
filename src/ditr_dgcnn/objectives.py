"""Independent masked reductions. Invalid rows are indexed before arithmetic."""
import math
import torch
import torch.nn.functional as F


def weights(dino, geometry):
    if any(not math.isfinite(v) or v < 0 for v in (dino, geometry)) or dino + geometry <= 0:
        raise ValueError('At least one finite positive objective weight is required')
    return {'valid_mask': dino, 'normal_valid': geometry}


def supervision_counts(data, objective_weights):
    counts = {}
    for name, weight in objective_weights.items():
        if weight <= 0:
            continue
        mask = data[name]
        if mask.dtype != torch.bool or mask.shape != (len(data['feat']),):
            raise ValueError(f'{name} must be a bool mask over flat input points')
        counts[name] = int(mask.sum())
    return counts


def normal_loss(prediction, target, valid):
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.shape[1] != 3 or valid.shape != prediction.shape[:1] or valid.dtype != torch.bool:
        raise ValueError('Normals require (N,3) predictions/targets and (N,) bool validity')
    if not valid.any():
        return prediction.sum() * 0
    p, t = prediction[valid].float(), target[valid].float()
    if not torch.isfinite(t).all() or not torch.allclose(t.norm(dim=1), torch.ones(len(t), device=t.device), atol=1e-4):
        raise ValueError('Valid geometric targets must be finite unit normals')
    dot = (F.normalize(p, dim=1, eps=1e-8) * t).sum(1).abs().clamp(max=1)
    return (1 - dot).mean()
