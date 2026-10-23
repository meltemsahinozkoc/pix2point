"""DGCNN student for feature distillation: the unchanged encoder plus a point-wise 256 -> 384 projection."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from baseline.common import sha256
from models.dgcnn import DGCNNEncoder
from models.graph_variants import DGCNNSegWithGraphPolicy


class DistillStudent(nn.Module):
    """(B, 6, N) -> projected (B, teacher_dim, N). `encoder` keys match DGCNNSegWithGraphPolicy.encoder."""

    def __init__(self, k: int = 20, emb_dims: int = 1024, teacher_dim: int = 384,
                 graph_mode: str = "dynamic", geometry_k: int = 64):
        super().__init__()
        # Build through the segmentation class so the encoder is the exact module fine-tuning loads into.
        self.encoder = DGCNNSegWithGraphPolicy(k=k, emb_dims=emb_dims, graph_mode=graph_mode,
                                               geometry_k=geometry_k).encoder
        self.projection = nn.Conv1d(DGCNNEncoder.out_dim, teacher_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.encoder(x))


def save_encoder(path: Path, student: DistillStudent, config: dict, extra: dict) -> None:
    """Encoder-only checkpoint: the projection head is dropped here, never loaded for fine-tuning."""
    torch.save({"encoder": student.encoder.state_dict(), "config": config, "kind": "DISTILLED_ENCODER", **extra}, path)


# Must agree between distillation and fine-tuning: the same room split (so no fine-tuning val room was a
# distillation room) and the same graph (k has no weights, so a strict load alone would not catch it).
MATCH_KEYS = ("split_seed", "val_fraction", "cache_root", "k", "emb_dims", "graph_mode")


def load_encoder(model: DGCNNSegWithGraphPolicy, path: Path, device: torch.device, config: dict | None = None) -> dict:
    """Strictly load a distilled encoder into a fresh segmentation model; the classifier stays freshly initialised."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("kind") != "DISTILLED_ENCODER":
        raise ValueError(f"{path} is not a distilled encoder checkpoint")
    if config is not None:
        differ = {k: (saved["config"][k], config[k]) for k in MATCH_KEYS if saved["config"][k] != config[k]}
        if differ:
            raise ValueError(f"distilled encoder and fine-tuning config disagree (distill, finetune): {differ}")
    model.encoder.load_state_dict(saved["encoder"], strict=True)
    return {"init_encoder": str(Path(path).resolve()), "init_encoder_sha256": sha256(Path(path)),
            "loaded_tensors": len(saved["encoder"]), "distill_config": saved["config"],
            "distill_epoch": saved.get("epoch")}
