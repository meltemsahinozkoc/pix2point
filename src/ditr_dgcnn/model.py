"""Pointcept registry adapters around the pinned Meltem DGCNN models."""
import torch
from torch import nn
from pointcept.models.builder import MODELS
from pointcept.models.losses import build_criteria
from ._vendor.models import DGCNNDistill, DGCNNSeg


def _batch_input(data, k, training):
    feat, offset = data["feat"], data["offset"]
    if not isinstance(feat, torch.Tensor) or feat.ndim != 2 or feat.shape[1] != 6:
        raise ValueError("feat must be a tensor with shape (sumN, 6)")
    if not isinstance(offset, torch.Tensor) or offset.ndim != 1 or len(offset) == 0 or offset.dtype not in (torch.int32, torch.int64):
        raise ValueError("offset must be a nonempty integer cumulative-endpoint tensor")
    ends = offset.detach().cpu().tolist()
    sizes = [end - start for start, end in zip([0] + ends[:-1], ends)]
    if ends[-1] != len(feat) or min(sizes) <= 0 or len(set(sizes)) != 1:
        raise ValueError("offset must describe equally sized nonempty samples covering feat")
    n = sizes[0]
    if training and n < k:
        raise ValueError(f"Training samples require N >= k ({k})")
    x = feat.float().reshape(len(sizes), n, 6).transpose(1, 2).contiguous()
    if not training and n < k + 1:
        indices = torch.arange(k + 1, device=x.device) % n
        x = x[:, :, indices]
    return x, n


@MODELS.register_module()
class CachedDGCNNDistiller(nn.Module):
    is_distillation = True

    def __init__(self, in_channels=6, k=20, emb_dims=1024, teacher_dim=384, criteria=None):
        super().__init__()
        if in_channels != 6 or teacher_dim != 384:
            raise ValueError("Dense cache baseline requires 6 input channels and 384 teacher dimensions")
        self.student = DGCNNDistill(in_channels, k, emb_dims, teacher_dim)
        self.criteria = build_criteria(criteria if criteria is not None else [dict(type="CosineLoss")])
        self.k = k

    def forward(self, data):
        x, n = _batch_input(data, self.k, self.training)
        target, valid = data["teacher_features"], data["valid_mask"]
        if target.shape != (len(data["feat"]), 384) or valid.shape != (len(target),) or valid.dtype != torch.bool:
            raise ValueError("teacher_features must be (sumN,384), valid_mask must be (sumN,) bool")
        prediction = self.student(x)[:, :, :n].transpose(1, 2).reshape(-1, 384)
        count = valid.sum()
        if int(count) == 0:
            loss = prediction.sum() * 0.0
        else:
            selected_target = target[valid].float()
            if not torch.isfinite(selected_target).all():
                raise ValueError("Valid teacher targets contain nonfinite values")
            loss = self.criteria(prediction[valid].float(), selected_target)
        return {"loss": loss, "valid_points": count.detach().float()}


@MODELS.register_module()
class CachedDGCNNSegmentor(nn.Module):
    is_distillation = False

    def __init__(self, in_channels=6, num_classes=13, k=20, emb_dims=1024,
                 dropout=0.5, criteria=None, ignore_index=-1):
        super().__init__()
        if in_channels != 6 or num_classes != 13:
            raise ValueError("S3DIS baseline requires 6 input channels and 13 classes")
        self.student = DGCNNSeg(in_channels, num_classes, k, emb_dims, dropout)
        self.criteria = build_criteria(criteria if criteria is not None else [dict(type="CrossEntropyLoss", ignore_index=ignore_index)])
        self.k, self.ignore_index = k, ignore_index

    def forward(self, data):
        x, n = _batch_input(data, self.k, self.training)
        logits = self.student(x)[:, :, :n].transpose(1, 2).reshape(-1, 13)
        result = {}
        if "segment" in data:
            segment = data["segment"]
            if segment.shape != (len(logits),) or segment.dtype != torch.int64:
                raise ValueError("segment must be (sumN,) int64")
            result["loss"] = self.criteria(logits.float(), segment) if torch.any(segment != self.ignore_index) else logits.sum() * 0.0
        elif self.training:
            raise ValueError("Training segmentation requires segment labels")
        if not self.training:
            result["seg_logits"] = logits
        return result
