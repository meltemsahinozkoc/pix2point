"""Frozen DINOv2-S extraction and registered-pixel feature sampling."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .config import sha256


def load_teacher(config):
    Path(config["torch_hub"]).mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(config["torch_hub"])
    model = torch.hub.load(config["model_repo"], config["model_name"], pretrained=True,
                           trust_repo=True, skip_validation=True)
    return model.requires_grad_(False).eval().to(config["device"])


@torch.inference_mode()
def extract_maps(model, image_paths, config):
    """Extract an ordered batch, retaining each image's original dimensions."""
    arrays, original_wh = [], []
    for path in image_paths:
        with Image.open(path) as image:
            original_wh.append(image.size)
            image = image.convert("RGB").resize((config["image_size"], config["image_size"]),
                                                resample=Image.Resampling.BICUBIC)
            arrays.append(np.asarray(image, dtype=np.float32) / 255.0)
    if not arrays:
        raise ValueError("At least one teacher image is required")
    # NCHW keeps patch projection consistent with the original single-image path.
    x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous().to(config["device"])
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    tokens = model.forward_features((x - mean) / std)["x_norm_patchtokens"]
    batch = len(original_wh)
    grid = config["image_size"] // config["patch_size"]
    if tokens.shape != (batch, grid * grid, config["feature_dim"]):
        raise ValueError(f"Unexpected DINOv2 token shape: {tuple(tokens.shape)}")
    if not torch.isfinite(tokens).all():
        raise ValueError("Teacher produced non-finite features")
    return tokens.transpose(1, 2).reshape(batch, config["feature_dim"], grid, grid), original_wh


@torch.inference_mode()
def extract_map(model, image_path, config):
    with Image.open(image_path) as image:
        original_wh = image.size
        image = image.convert("RGB").resize((config["image_size"], config["image_size"]),
                                            resample=Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(config["device"])
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    tokens = model.forward_features((x - mean) / std)["x_norm_patchtokens"]
    grid = config["image_size"] // config["patch_size"]
    if tokens.shape != (1, grid * grid, config["feature_dim"]):
        raise ValueError(f"Unexpected DINOv2 token shape: {tuple(tokens.shape)}")
    if not torch.isfinite(tokens).all():
        raise ValueError("Teacher produced non-finite features")
    return tokens.transpose(1, 2).reshape(1, config["feature_dim"], grid, grid), original_wh


@torch.inference_mode()
def sample_features(feature_map, uv, original_wh):
    """Sample float pixel centers (x,y), with no image crop or padding.

    PIL resize and patch-center transforms reduce to
    grid=2*(uv+0.5)/original_WH-1 for align_corners=False.
    Border extension is used at the image boundary.
    """
    if feature_map.ndim != 4 or feature_map.shape[0] != 1 or not feature_map.is_floating_point():
        raise ValueError("feature_map must be floating (1,C,H,W)")
    uv = torch.as_tensor(uv, dtype=torch.float32, device=feature_map.device)
    size = uv.new_tensor(original_wh)
    if uv.ndim != 2 or uv.shape[1] != 2 or size.shape != (2,):
        raise ValueError("uv must be (N,2) and original_wh must be (width,height)")
    if not torch.isfinite(uv).all() or not torch.isfinite(size).all() or not (size > 0).all():
        raise ValueError("Pixel coordinates and image dimensions must be finite")
    if len(uv) == 0:
        return feature_map.new_empty((0, feature_map.shape[1]))
    grid = (2 * (uv + .5) / size - 1).reshape(1, 1, -1, 2)
    return F.grid_sample(feature_map.float(), grid, mode="bilinear",
                         padding_mode="border", align_corners=False)[0, :, 0].T


def teacher_metadata(model, config):
    weights = Path(config["torch_hub"]) / "checkpoints" / "dinov2_vits14_pretrain.pth"
    return dict(model=config["model_name"], repository=config["model_repo"],
                checkpoint=str(weights), checkpoint_sha256=sha256(weights),
                torch_version=str(torch.__version__),
                parameters=sum(p.numel() for p in model.parameters()),
                requires_grad=any(p.requires_grad for p in model.parameters()),
                eval_mode=not model.training, patch_size=config["patch_size"],
                feature_dim=config["feature_dim"], input_size=[config["image_size"]] * 2,
                normalization=dict(mean=[.485, .456, .406], std=[.229, .224, .225]),
                image_transform="PIL RGB, bicubic square resize, no crop/pad/augmentation",
                pixel_to_feature="2*(uv+0.5)/original_WH-1; bilinear grid_sample; align_corners=False; border")


@torch.inference_mode()
def setup_teacher(db_root):
    """Fetch the pinned teacher on CPU and validate a small spatial forward."""
    from .batch import area3_layout
    from .config import DEFAULTS, write_json

    layout = area3_layout(db_root)
    config = dict(DEFAULTS, torch_hub=str(layout["torch_hub"]), device="cpu")
    model = load_teacher(config)
    patch = model.patch_embed.patch_size
    patch = (patch, patch) if isinstance(patch, int) else tuple(patch)
    if patch != (14, 14) or model.embed_dim != 384:
        raise ValueError("Expected DINOv2-S with patch size 14 and feature dimension 384")
    if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Teacher setup requires a frozen model in eval mode")
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Teacher setup must run on CPU")
    # Two patches on each axis validate spatial output without a full image run.
    tokens = model.forward_features(torch.zeros(1, 3, 28, 28))["x_norm_patchtokens"]
    if tokens.shape != (1, 4, 384) or not torch.isfinite(tokens).all():
        raise ValueError("Unexpected or non-finite DINOv2-S patch features during setup")
    result = dict(schema_version=1, status="PASS", **teacher_metadata(model, config),
                  validation_device="cpu", validation_input_size=[28, 28],
                  validation_token_shape=list(tokens.shape))
    write_json(layout["torch_hub"] / "setup.json", result)
    return result
