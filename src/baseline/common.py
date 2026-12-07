"""Configuration, provenance and storage policy shared by the baseline CLIs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# Hosts without the default dataset mount set PIX2POINT_NAS_ROOT to their dataset store.
NAS_ROOT = Path(os.environ.get("PIX2POINT_NAS_ROOT") or "/home/nas3/user/wooseok/DB")
if not NAS_ROOT.is_absolute() or len(NAS_ROOT.parts) < 3:
    raise ValueError(f"PIX2POINT_NAS_ROOT must be an absolute dataset directory, got {str(NAS_ROOT)!r}")
DATA_ROOT = NAS_ROOT / "S3DIS/Stanford3dDataset_v1.2"
CACHE_ROOT = NAS_ROOT / "S3DIS/pix2point-cache"


def nas_path(path: str | Path) -> Path:
    """Resolve first so symlinks cannot redirect dataset writes locally."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(NAS_ROOT.resolve()):
        raise ValueError(f"Dataset and cache paths must be under {NAS_ROOT}: {resolved}")
    return resolved


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_config(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text())
    required = {"kind", "data_root", "cache_root", "output_dir", "split_seed", "seed",
                "label_fraction", "val_fraction", "num_points", "block_size", "voxel_size",
                "batch_size", "epochs", "steps_per_epoch", "lr", "k", "emb_dims", "dropout", "device",
                "graph_mode", "geometry_k", "rgb_noise_std", "noise_seed", "clean_graph_replay"}
    if set(config) != required:
        raise ValueError(f"Config fields differ: missing={required - set(config)}, unknown={set(config) - required}")
    if config["kind"] not in {"REAL_SCRATCH", "SYNTHETIC_SMOKE"}:
        raise ValueError("kind must be REAL_SCRATCH or SYNTHETIC_SMOKE")
    for key in ("data_root", "cache_root"):
        config[key] = str(nas_path(config[key]))
    if config["label_fraction"] not in (0.25, 1.0) or not 0 < config["val_fraction"] < 1:
        raise ValueError("label_fraction must be 0.25 or 1.0; val_fraction must be in (0,1)")
    for key in ("num_points", "batch_size", "epochs", "steps_per_epoch", "k", "emb_dims"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(config["clean_graph_replay"], bool):
        raise ValueError("clean_graph_replay must be boolean")
    if config["graph_mode"] not in {"dynamic", "geometry_limited", "static_xyz"}:
        raise ValueError("graph_mode must be dynamic, geometry_limited or static_xyz")
    if not isinstance(config["geometry_k"], int) or config["geometry_k"] < config["k"]:
        raise ValueError("geometry_k must be an integer >= k")
    if not __import__("math").isfinite(config["rgb_noise_std"]) or config["rgb_noise_std"] < 0:
        raise ValueError("rgb_noise_std must be finite and nonnegative")
    for key in ("noise_seed", "seed", "split_seed"):
        if not isinstance(config[key], int) or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config["num_points"] < max(config["k"], 2):
        raise ValueError("num_points must be >= k and >= 2")
    if config["lr"] <= 0 or config["block_size"] <= 0 or config["voxel_size"] < 0:
        raise ValueError("lr/block_size must be positive; voxel_size must be nonnegative")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0,1)")
    synthetic = (Path(config["data_root"]) / "SYNTHETIC_SMOKE.json").exists()
    if synthetic and config["kind"] != "SYNTHETIC_SMOKE":
        raise ValueError("Synthetic data must never be labeled REAL_SCRATCH")
    return config
