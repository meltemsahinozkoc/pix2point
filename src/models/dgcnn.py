"""DGCNN (EdgeConv) for S3DIS semantic segmentation.

References
  [1] Wang et al., "Dynamic Graph CNN for Learning on Point Clouds", ACM TOG 2019 (arXiv:1801.07829).
  [2] An Tao's PyTorch port, github.com/antao97/dgcnn.pytorch, `model.py` (`knn`, `get_graph_feature`,
      `DGCNN_semseg_s3dis`), which is the code this file was checked against.

Faithful to [1]/[2]
  - Edge feature h(x_i, x_j) = MLP([x_j - x_i, x_i]) over the k nearest neighbours (self included), max-aggregated.
  - Dynamic graph: layers 2 and 3 recompute kNN in the previous layer's *feature* space.
  - Widths: EdgeConv(64,64) -> EdgeConv(64,64) -> EdgeConv(64); concat(192) -> 1024-d conv -> global max pool ->
    concat with the 192 local features (1216) -> 512 -> 256 -> dropout 0.5 -> classifier. BN + LeakyReLU(0.2) throughout.
  - k = 20, kNN by squared Euclidean distance via the matmul expansion.

Deliberate differences
  - Input is 6 channels (xyz, rgb) as produced by `s3dis.make_sample`, not the 9-channel block+room-normalised input
    used for S3DIS in [1]/[2]. The first graph is built on xyz only (as [2] does on its coordinate slice); EdgeConv
    still sees all 6 channels (edge input is 12-d, so conv1 is 12->64 rather than 18->64).
  - Device-agnostic (the reference hardcodes `cuda`); kNN runs under `no_grad` since indices are not differentiable.
  - Classifier 1x1 conv has a bias (reference: none). No T-Net (neither semseg model in [1]/[2] uses one).
  - Inputs/targets: x (B, 6, N) float, y (B, N) int64; this module is a pure model (no data loading, no training loop).

Reuse for distillation: `DGCNNEncoder` returns the 256-d per-point embedding (B, 256, N) before dropout/classifier;
attach a projection head to it without touching the rest.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """Indices (B, N, k) of the k nearest points (self included) for features x of shape (B, C, N)."""
    if x.ndim != 3:
        raise ValueError(f"expected (B, C, N), got {tuple(x.shape)}")
    if x.size(2) < k:
        raise ValueError(f"need N >= k, got N={x.size(2)}, k={k}")
    with torch.no_grad():
        x = x.float()  # keep distances in fp32 even under autocast
        inner = -2 * torch.matmul(x.transpose(2, 1), x)
        xx = (x ** 2).sum(dim=1, keepdim=True)
        return (-xx - inner - xx.transpose(2, 1)).topk(k, dim=-1)[1]


def edge_features(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """EdgeConv input: (B, C, N) + idx (B, N, k) -> (B, 2C, N, k) = [x_j - x_i ; x_i]."""
    B, C, N = x.shape
    xt = x.transpose(1, 2)                                              # (B, N, C)
    nbr = xt[torch.arange(B, device=x.device)[:, None, None], idx]      # (B, N, k, C)
    ctr = xt.unsqueeze(2).expand_as(nbr)
    return torch.cat((nbr - ctr, ctr), dim=3).permute(0, 3, 1, 2).contiguous()


def _cbr(cin: int, cout: int, dim: int) -> nn.Sequential:
    conv, bn = (nn.Conv2d, nn.BatchNorm2d) if dim == 2 else (nn.Conv1d, nn.BatchNorm1d)
    return nn.Sequential(conv(cin, cout, 1, bias=False), bn(cout), nn.LeakyReLU(0.2))


class DGCNNEncoder(nn.Module):
    """Per-point DGCNN features: (B, in_channels, N) -> (B, 256, N)."""
    out_dim = 256

    def __init__(self, in_channels: int = 6, k: int = 20, emb_dims: int = 1024, knn_channels: int = 3):
        super().__init__()
        self.in_channels, self.k, self.emb_dims, self.knn_channels = in_channels, k, emb_dims, knn_channels
        self.ec1 = nn.Sequential(_cbr(2 * in_channels, 64, 2), _cbr(64, 64, 2))
        self.ec2 = nn.Sequential(_cbr(128, 64, 2), _cbr(64, 64, 2))
        self.ec3 = _cbr(128, 64, 2)
        self.glob = _cbr(192, emb_dims, 1)
        self.head = nn.Sequential(_cbr(emb_dims + 192, 512, 1), _cbr(512, 256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.size(2)
        x1 = self.ec1(edge_features(x, knn(x[:, :self.knn_channels], self.k))).max(dim=-1)[0]   # graph in xyz
        x2 = self.ec2(edge_features(x1, knn(x1, self.k))).max(dim=-1)[0]                        # graph in feature space
        x3 = self.ec3(edge_features(x2, knn(x2, self.k))).max(dim=-1)[0]
        local = torch.cat((x1, x2, x3), dim=1)                                                   # (B, 192, N)
        g = self.glob(local).max(dim=-1, keepdim=True)[0]                                        # (B, emb, 1)
        return self.head(torch.cat((g.expand(-1, -1, N), local), dim=1))

    def config(self) -> dict:
        return dict(in_channels=self.in_channels, k=self.k, emb_dims=self.emb_dims, knn_channels=self.knn_channels)


class DGCNNSeg(nn.Module):
    """DGCNN segmentation: (B, 6, N) -> logits (B, num_classes, N). `return_embedding=True` also returns (B, 256, N)."""

    def __init__(self, in_channels: int = 6, num_classes: int = 13, k: int = 20, emb_dims: int = 1024,
                 dropout: float = 0.5):
        super().__init__()
        self.encoder = DGCNNEncoder(in_channels, k, emb_dims)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Conv1d(DGCNNEncoder.out_dim, num_classes, 1)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        emb = self.encoder(x)
        logits = self.classifier(self.drop(emb))
        return (logits, emb) if return_embedding else logits


def to_model_input(feats) -> torch.Tensor:
    """(N, 6) or (B, N, 6) array/tensor from `s3dis.make_sample` -> contiguous float32 (B, 6, N)."""
    t = torch.as_tensor(np.asarray(feats) if not torch.is_tensor(feats) else feats, dtype=torch.float32)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3 or t.size(-1) != 6:
        raise ValueError(f"expected (N, 6) or (B, N, 6), got {tuple(t.shape)}")
    return t.transpose(1, 2).contiguous()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
