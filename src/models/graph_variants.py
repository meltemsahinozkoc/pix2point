"""Parameter-matched DGCNN graph policies for a bounded S3DIS robustness pilot.

Only neighbor selection changes relative to models.dgcnn; EdgeConv layers,
head, dropout and state_dict keys are unchanged. First-layer graphs default to
input XYZ. geometry_limited restricts subsequent feature kNN to geometry_k
nearest XYZ candidates fixed per forward pass within the sampled input block.
These are neither whole-room neighborhoods nor a fixed metric radius.

As in the original model, kNN may include self; tie-breaking for repeated or
equidistant points is unspecified. Diagnostics must account for those cases.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .dgcnn import DGCNNEncoder, DGCNNSeg, edge_features, knn

GRAPH_MODES = ("dynamic", "static_xyz", "geometry_limited")
_GRAPH_LAYERS = ("layer1", "layer2", "layer3")


def knn_in_candidates(x: torch.Tensor, candidate_idx: torch.Tensor, k: int) -> torch.Tensor:
    """Feature kNN within candidates: (B,C,N), (B,N,M) -> (B,N,k).

    Indices must be long and on x.device. Selection uses float32 under no_grad;
    downstream EdgeConv still differentiates center and neighbor features.
    """
    if x.ndim != 3:
        raise ValueError(f"expected x (B, C, N), got {tuple(x.shape)}")
    if candidate_idx.ndim != 3 or candidate_idx.shape[:2] != (x.size(0), x.size(2)):
        raise ValueError("candidate_idx must have shape (B, N, M) matching x")
    if candidate_idx.dtype != torch.long or candidate_idx.device != x.device:
        raise ValueError("candidate_idx must be torch.long on x.device")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= candidate_idx.size(2):
        raise ValueError(f"need 1 <= k <= M, got k={k}, M={candidate_idx.size(2)}")
    with torch.no_grad():
        xt = x.float().transpose(1, 2)
        neighbors = xt[torch.arange(x.size(0), device=x.device)[:, None, None], candidate_idx]
        distances = (neighbors - xt.unsqueeze(2)).square().sum(dim=-1)
        within_candidates = distances.topk(k, dim=-1, largest=False)[1]
        return candidate_idx.gather(-1, within_candidates)


def nonself_neighbor_jaccard(clean_idx: torch.Tensor, noisy_idx: torch.Tensor) -> torch.Tensor:
    """Per-query Jaccard (B,N) for matched, unique, nonpadded input points.

    Remove query self-indices before comparing neighbor sets. Both inputs are
    (B,N,k) long indices with unique neighbors per query, as returned by kNN.
    This helper does NOT deduplicate repeated raw point IDs: callers must use
    fixed blocks without duplicated/padded raw points. An empty union is NaN.
    """
    if clean_idx.shape != noisy_idx.shape or clean_idx.ndim != 3:
        raise ValueError("graphs must have matching (B, N, k) shapes")
    if clean_idx.dtype != torch.long or noisy_idx.dtype != torch.long or clean_idx.device != noisy_idx.device:
        raise ValueError("graphs must be torch.long on the same device")
    with torch.no_grad():
        query = torch.arange(clean_idx.size(1), device=clean_idx.device)[None, :, None]
        valid_clean, valid_noisy = clean_idx != query, noisy_idx != query
        match = (clean_idx.unsqueeze(-1) == noisy_idx.unsqueeze(-2)) & valid_noisy.unsqueeze(-2)
        intersection = (match.any(-1) & valid_clean).sum(-1)
        union = valid_clean.sum(-1) + valid_noisy.sum(-1) - intersection
        return torch.where(union > 0, intersection.float() / union, torch.nan)


def _validate_graphs(x: torch.Tensor, graphs, k: int, *, partial=False):
    if not isinstance(graphs, Mapping):
        raise ValueError("graphs must be a mapping of layer names to indices")
    if partial and not set(graphs).issubset(_GRAPH_LAYERS):
        raise ValueError("graph_overrides may contain only layer1, layer2, layer3")
    if not partial and set(graphs) != set(_GRAPH_LAYERS):
        raise ValueError("fixed graphs must contain exactly layer1, layer2, layer3")
    expected = (x.size(0), x.size(2), k)
    for name, idx in graphs.items():
        if not isinstance(idx, torch.Tensor) or tuple(idx.shape) != expected:
            raise ValueError(f"fixed {name} must have shape {expected}")
        if idx.dtype != torch.long or idx.device != x.device:
            raise ValueError(f"fixed {name} must be torch.long on x.device")
        if idx.numel() and (idx.min().item() < 0 or idx.max().item() >= x.size(2)):
            raise ValueError(f"fixed {name} contains out-of-range point indices")
    return dict(graphs)


class _GraphPolicyEncoder(DGCNNEncoder):
    """Original DGCNNEncoder modules with configurable neighbor indices."""

    def __init__(self, in_channels, k, emb_dims, graph_mode, geometry_k):
        super().__init__(in_channels=in_channels, k=k, emb_dims=emb_dims)
        self.graph_mode, self.geometry_k = graph_mode, geometry_k

    def forward_with_graphs(self, x: torch.Tensor, graphs=None, *, graph_overrides=None):
        if x.ndim != 3 or x.size(1) < 3:
            raise ValueError(f"expected (B, C, N) with XYZ first, got {tuple(x.shape)}")
        if graphs is not None and graph_overrides is not None:
            raise ValueError("pass either graphs or graph_overrides, not both")
        fixed = {}
        if graphs is not None:
            fixed = _validate_graphs(x, graphs, self.k)
        elif graph_overrides is not None:
            fixed = _validate_graphs(x, graph_overrides, self.k, partial=True)
        missing_later = any(layer not in fixed for layer in ("layer2", "layer3"))
        needs_candidates = self.graph_mode == "geometry_limited" and missing_later
        if needs_candidates and x.size(2) < self.geometry_k:
            raise ValueError(f"need N >= geometry_k, got N={x.size(2)}, geometry_k={self.geometry_k}")
        xyz_idx = None
        if "layer1" not in fixed or (self.graph_mode == "static_xyz" and missing_later):
            xyz_idx = knn(x[:, :3], self.k)
        idx1 = fixed["layer1"] if "layer1" in fixed else xyz_idx
        candidates = None
        if needs_candidates:
            candidates = knn(x[:, :3], self.geometry_k)

        def next_graph(features, layer):
            if layer in fixed:
                return fixed[layer]
            if self.graph_mode == "static_xyz":
                return xyz_idx
            if self.graph_mode == "geometry_limited":
                return knn_in_candidates(features, candidates, self.k)
            return knn(features, self.k)

        x1 = self.ec1(edge_features(x, idx1)).max(dim=-1)[0]
        idx2 = next_graph(x1, "layer2")
        x2 = self.ec2(edge_features(x1, idx2)).max(dim=-1)[0]
        idx3 = next_graph(x2, "layer3")
        x3 = self.ec3(edge_features(x2, idx3)).max(dim=-1)[0]
        local = torch.cat((x1, x2, x3), dim=1)
        g = self.glob(local).max(dim=-1, keepdim=True)[0]
        emb = self.head(torch.cat((g.expand(-1, -1, x.size(2)), local), dim=1))
        return emb, {"layer1": idx1, "layer2": idx2, "layer3": idx3}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_graphs(x)[0]


class DGCNNSegWithGraphPolicy(DGCNNSeg):
    """Drop-in DGCNNSeg with parameter-matched graph ablations.

    forward(x, return_embedding=False) is inherited unchanged. Checkpoints load
    strictly from/to original DGCNNSeg. geometry_limited requires
    k <= geometry_k <= N; no implicit clamp changes the policy with input size.
    Other modes ignore geometry_k. There are no additional trainable weights.
    """

    def __init__(self, in_channels=6, num_classes=13, k=20, emb_dims=1024,
                 dropout=0.5, graph_mode="dynamic", geometry_k=64):
        if graph_mode not in GRAPH_MODES:
            raise ValueError(f"graph_mode must be one of {GRAPH_MODES}, got {graph_mode!r}")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        if in_channels < 3:
            raise ValueError("in_channels must include at least three XYZ channels")
        if graph_mode == "geometry_limited" and (
            not isinstance(geometry_k, int) or isinstance(geometry_k, bool) or geometry_k < k
        ):
            raise ValueError("geometry_limited requires integer geometry_k >= k")
        # Reuse the encoder's original layers once, retaining all module names.
        nn.Module.__init__(self)
        self.encoder = _GraphPolicyEncoder(in_channels, k, emb_dims, graph_mode, geometry_k)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Conv1d(DGCNNEncoder.out_dim, num_classes, 1)

    def forward_with_graphs(self, x: torch.Tensor, graphs=None, *, graph_overrides=None):
        """Return (logits, {layer1, layer2, layer3: (B,N,k) indices}).

        Optional graphs replay fixed indices with the same weights and current
        input features. Replaying clean-input graphs on corrupted features is an
        oracle mechanism diagnostic, not an inference method: clean graphs are
        unavailable in real corrupted-input deployment. Use eval() to remove
        dropout and BatchNorm update differences in clean/noisy comparisons.

        graph_overrides fixes only the specified layers. Every other graph uses
        its normal policy with the current features, including changes caused
        by earlier overrides. It cannot be combined with full graphs replay.
        """
        emb, used_graphs = self.encoder.forward_with_graphs(x, graphs, graph_overrides=graph_overrides)
        return self.classifier(self.drop(emb)), used_graphs
