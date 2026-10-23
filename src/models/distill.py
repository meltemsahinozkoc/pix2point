"""DGCNN student for DINOv2-S feature distillation, and encoder transfer to `DGCNNSeg`.

Shapes: x (B, 6, N) -> embedding (B, 256, N) -> projection (B, 384, N).
Teacher targets are channel-last (B, N, 384) with a validity mask (B, N), matching the data side.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dgcnn import DGCNNEncoder

TEACHER_DIM = 384  # DINOv2 ViT-S/14 patch-feature width
CHECKPOINT_FORMAT = "pix2point-dgcnn-encoder-v1"


class ProjectionHead(nn.Module):
    """Linear per-point map from the student embedding to the teacher space: (B, 256, N) -> (B, 384, N)."""

    def __init__(self, in_dim: int = DGCNNEncoder.out_dim, out_dim: int = TEACHER_DIM):
        super().__init__()
        self.proj = nn.Conv1d(in_dim, out_dim, 1)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.proj(emb)


class DGCNNDistill(nn.Module):
    """Encoder + projection head: (B, 6, N) -> (B, 384, N). `return_embedding=True` also returns (B, 256, N)."""

    def __init__(self, in_channels: int = 6, k: int = 20, emb_dims: int = 1024, teacher_dim: int = TEACHER_DIM):
        super().__init__()
        self.encoder = DGCNNEncoder(in_channels, k, emb_dims)
        self.projector = ProjectionHead(DGCNNEncoder.out_dim, teacher_dim)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        emb = self.encoder(x)
        out = self.projector(emb)
        return (out, emb) if return_embedding else out


def masked_cosine_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Mean (1 - cos) over valid points. pred (B, D, N), target (B, N, D), valid (B, N) bool.

    Returns (loss, n_valid). With no valid point the loss is a graph-connected zero, so callers
    can skip the optimizer step (and count the batch) without special-casing backward.
    """
    B, D, N = pred.shape
    if target.shape != (B, N, D) or valid.shape != (B, N):
        raise ValueError(f"pred {tuple(pred.shape)} needs target {(B, N, D)} and valid {(B, N)}, "
                         f"got {tuple(target.shape)} and {tuple(valid.shape)}")
    valid = valid.bool()
    n_valid = int(valid.sum())
    if n_valid == 0:
        return pred.sum() * 0.0, 0
    target = torch.where(valid[..., None], target.float(), torch.zeros((), device=target.device))
    cos = F.cosine_similarity(pred.float().transpose(1, 2), target, dim=-1)   # (B, N)
    return (1.0 - cos)[valid].mean(), n_valid


def save_encoder(model: nn.Module, path: str | Path, **meta) -> None:
    """Save `model.encoder` (from DGCNNDistill or DGCNNSeg) with its config and free-form metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format=CHECKPOINT_FORMAT, encoder_config=model.encoder.config(),
                    encoder=model.encoder.state_dict(), meta=meta), path)


def load_encoder(model: nn.Module, path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    """Load encoder weights into `model.encoder` (strict); heads are left untouched. Returns the checkpoint."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
    if ckpt["encoder_config"] != model.encoder.config():
        raise ValueError(f"encoder config mismatch: checkpoint {ckpt['encoder_config']} vs model {model.encoder.config()}")
    model.encoder.load_state_dict(ckpt["encoder"], strict=True)
    return ckpt
