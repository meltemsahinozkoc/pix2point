"""Masked cosine distillation loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_cosine_loss(student: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """mean(1 - cos(student_p, target_p)) over valid points only.

    student (B, C, N), target (B, N, C), valid (B, N) bool. Returns (loss, mean cosine over valid points).
    With no valid point the loss is an exact zero still attached to the graph (zero gradients) and the
    cosine is NaN, so callers can count and log such batches instead of crashing.
    """
    if student.ndim != 3 or target.shape != (student.size(0), student.size(2), student.size(1)):
        raise ValueError(f"student (B,C,N) {tuple(student.shape)} and target (B,N,C) {tuple(target.shape)} disagree")
    if valid.shape != target.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("valid must be a (B, N) bool mask")
    if not valid.any():
        return student.sum() * 0., torch.tensor(float("nan"), device=student.device)
    s = student.transpose(1, 2)[valid].float()
    cos = F.cosine_similarity(s, target[valid].float(), dim=1)
    return (1. - cos).mean(), cos.detach().mean()
