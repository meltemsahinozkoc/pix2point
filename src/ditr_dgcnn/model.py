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

    def __init__(self, in_channels=6, k=20, emb_dims=1024, teacher_dim=384, criteria=None,
                 dino_weight=1., geometry_weight=0., backbone="dgcnn"):
        super().__init__()
        from .objectives import weights
        self.objective_weights = weights(dino_weight, geometry_weight)
        if in_channels != 6 or teacher_dim != 384:
            raise ValueError("Require XYZRGB and 384 teacher dimensions")
        if backbone == "dgcnn":
            self.student = DGCNNDistill(in_channels, k, emb_dims, teacher_dim)
        elif backbone == "ptv3":
            from .ptv3 import PTv3Student
            self.student = PTv3Student()
        else:
            raise ValueError("Unknown backbone")
        # Fork only the auxiliary head RNG: matched encoder/projector and next RNG draw.
        if geometry_weight > 0:
            with torch.random.fork_rng(devices=[]):
                self.normal_head = nn.Conv1d(256, 3, 1)
        self.criteria = build_criteria(criteria if criteria is not None else [dict(type="CosineLoss")])
        self.k = k

    def forward(self, data):
        from .objectives import supervision_counts, normal_loss
        counts = supervision_counts(data, self.objective_weights)
        x, n = _batch_input(data, self.k, self.training)
        embedding = self.student.encoder(x)
        result = {}
        losses = []
        if self.objective_weights["valid_mask"] > 0:
            prediction = self.student.projector(embedding)[:, :, :n].transpose(1, 2).reshape(-1,384)
            target, valid = data["teacher_features"], data["valid_mask"]
            if target.shape != prediction.shape:
                raise ValueError("teacher_features must be (sumN,384)")
            if not torch.isfinite(target[valid]).all():
                raise ValueError("Valid teacher targets contain nonfinite values")
            loss = self.criteria(prediction[valid].float(), target[valid].float()) if counts["valid_mask"] else prediction.sum()*0
            result["dino_loss"] = loss
            losses.append(self.objective_weights["valid_mask"] * loss)
        if self.objective_weights["normal_valid"] > 0:
            prediction = self.normal_head(embedding)[:, :, :n].transpose(1,2).reshape(-1,3)
            loss = normal_loss(prediction, data["normals"], data["normal_valid"])
            result["geometry_loss"] = loss
            losses.append(self.objective_weights["normal_valid"] * loss)
        result.update(loss=sum(losses), valid_points=embedding.new_tensor(counts.get("valid_mask",0)),
                      normal_points=embedding.new_tensor(counts.get("normal_valid",0)))
        return result


@MODELS.register_module()
class CachedDGCNNSegmentor(nn.Module):
    is_distillation = False

    def __init__(self, in_channels=6, num_classes=13, k=20, emb_dims=1024,
                 dropout=0.5, criteria=None, ignore_index=-1, backbone="dgcnn"):
        super().__init__()
        if in_channels != 6 or num_classes != 13:
            raise ValueError("S3DIS baseline requires 6 input channels and 13 classes")
        if backbone == "dgcnn":
            self.student = DGCNNSeg(in_channels, num_classes, k, emb_dims, dropout)
        elif backbone == "ptv3":
            from .ptv3 import PTv3Student
            self.student = PTv3Student(segmentation=True, dropout=dropout)
        else:
            raise ValueError("Unknown backbone")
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
