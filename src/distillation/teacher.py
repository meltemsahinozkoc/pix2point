"""Frozen DINOv2-S patch-feature teacher and a per-room feature cache.

Preprocessing (recorded with every cache): RGB uint8 -> square PIL bicubic resize to image_size x image_size
(no crop, so the image keeps full field of view and pixel->grid mapping is a pure per-axis scale) ->
[0, 1] -> ImageNet mean/std normalisation. image_size must be a multiple of the 14-pixel patch; 518 gives
the 37 x 37 grid DINOv2 was trained at. Only `x_norm_patchtokens` are kept: the CLS token (and register
tokens, absent in dinov2_vits14) never enter the spatial map.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch import nn

from baseline.common import sha256, write_json

HUB_REPO = "facebookresearch/dinov2"
HUB_REF = "main"
HUB_MODEL = "dinov2_vits14"
FEATURE_DIM = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Preprocess:
    image_size: int = 518
    patch_size: int = 14
    interpolation: str = "bicubic"
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD

    def __post_init__(self):
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be a multiple of patch_size")
        if self.interpolation != "bicubic":
            raise ValueError("only bicubic resizing is implemented")

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    def to_dict(self) -> dict:
        return {**asdict(self), "mean": list(self.mean), "std": list(self.std), "grid": self.grid,
                "resize": "PIL.Image.resize((image_size, image_size), BICUBIC) on uint8 RGB, no crop",
                "pixel_to_patch": "row = floor(v * image_size / H / patch_size), col = floor(u * image_size / W / patch_size), "
                                  "(u, v) continuous pixel coords of the original H x W image; clamped to [0, grid-1]"}

    def image_to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        from PIL import Image
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("expected uint8 (H, W, 3) RGB")
        resized = Image.fromarray(rgb).resize((self.image_size, self.image_size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255.
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        return (x - mean) / std


def patch_coordinates(uv, image_hw, pre):
    """Continuous original-image pixel coords (N, 2) as (u, v) -> patch coordinates (row, col) before floor."""
    height, width = image_hw
    col = np.asarray(uv[:, 0], np.float64) * pre.image_size / width / pre.patch_size
    row = np.asarray(uv[:, 1], np.float64) * pre.image_size / height / pre.patch_size
    return np.stack([row, col], 1)


def pixel_to_patch(uv, image_hw, pre):
    """Continuous original-image pixel coords (N, 2) as (u, v) -> integer patch (row, col), direct assignment."""
    return np.clip(np.floor(patch_coordinates(uv, image_hw, pre)), 0, pre.grid - 1).astype(np.int64)


class DinoV2Teacher(nn.Module):
    """Frozen DINOv2 patch features: normalised images (B, 3, S, S) -> (B, 384, S/14, S/14)."""

    def __init__(self, backbone: nn.Module | None = None, pre: Preprocess = Preprocess(), amp: bool = True):
        super().__init__()
        # An explicit ref and skip_validation let a pre-filled hub cache load without network access. "main" is a
        # branch, not a commit: the cache's code commit is recorded from .source_commit by teacher_metadata.
        self.backbone = backbone if backbone is not None else torch.hub.load(
            f"{HUB_REPO}:{HUB_REF}", HUB_MODEL, trust_repo=True, skip_validation=True)
        self.pre, self.amp = pre, amp
        self.backbone.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)  # the teacher never leaves eval mode (no dropout / drop-path)

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, _, H, W = images.shape
        if H != self.pre.image_size or W != self.pre.image_size:
            raise ValueError(f"expected {self.pre.image_size}x{self.pre.image_size} inputs, got {H}x{W}")
        use_amp = self.amp and images.is_cuda
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            tokens = self.backbone.forward_features(images)["x_norm_patchtokens"]
        g = self.pre.grid
        if tokens.shape[1] != g * g:
            raise ValueError(f"expected {g * g} patch tokens, got {tokens.shape[1]}")
        return tokens.float().transpose(1, 2).reshape(B, tokens.shape[2], g, g)


def teacher_metadata(teacher: DinoV2Teacher) -> dict:
    meta = {"hub_repo": HUB_REPO, "hub_ref": HUB_REF, "hub_model": HUB_MODEL, "feature_dim": FEATURE_DIM,
            "tokens": "x_norm_patchtokens only (CLS/register tokens excluded)",
            "preprocess": teacher.pre.to_dict(), "amp_fp16": teacher.amp, "frozen": True, "mode": "eval",
            "cache_dtype": "float16", "torch": torch.__version__}
    hub = Path(torch.hub.get_dir())
    commit = hub / f"{HUB_REPO.replace('/', '_')}_{HUB_REF}" / ".source_commit"  # written when the cache is filled by hand
    if commit.is_file():
        meta["hub_code_commit"] = commit.read_text().strip()
    weights = hub / "checkpoints" / f"{HUB_MODEL}_pretrain.pth"
    if weights.is_file():
        meta["weights_path"] = str(weights)
        meta["weights_sha256"] = sha256(weights)
    return meta


# ----------------------------------------------------------------------------- per-room cache
def save_room_features(root: Path, room_id: str, view_ids: list[str], features: np.ndarray,
                       image_hw: list[tuple[int, int]], metadata: dict) -> Path:
    """Atomic write of (V, C, G, G) float16 features for one S3DIS room id; refuses to overwrite."""
    target = Path(root) / "rooms" / room_id
    if target.exists():
        raise FileExistsError(f"feature cache exists: {target}")
    if features.ndim != 4 or len(view_ids) != len(features) or len(image_hw) != len(features):
        raise ValueError("features must be (V, C, G, G) with one view id and image size per view")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        np.save(staging / "features.npy", features.astype(np.float16), allow_pickle=False)
        write_json(staging / "views.json", {"room_id": room_id, "view_ids": view_ids,
                                            "image_hw": [list(map(int, hw)) for hw in image_hw],
                                            "shape": list(features.shape), "teacher": metadata,
                                            "features_sha256": sha256(staging / "features.npy")})
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return target


def load_room_features(root: Path, room_id: str, verify: bool = True) -> tuple[np.ndarray, dict]:
    directory = Path(root) / "rooms" / room_id
    meta = json.loads((directory / "views.json").read_text())
    if verify and sha256(directory / "features.npy") != meta["features_sha256"]:
        raise ValueError(f"{room_id}: corrupt feature cache")
    features = np.load(directory / "features.npy", mmap_mode="r", allow_pickle=False)
    if list(features.shape) != meta["shape"]:
        raise ValueError(f"{room_id}: feature shape differs from views.json")
    return features, meta
