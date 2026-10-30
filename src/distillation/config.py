"""Strict JSON configs and run provenance for the teacher, distillation and fine-tuning CLIs."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before any cuBLAS handle, as in baseline.runner

import numpy as np
import torch

from baseline.common import nas_path, sha256, write_json
from distillation.stanford2d3ds import CAMERA_CONVENTIONS

REPO = Path(__file__).resolve().parents[2]
_TRAIN_KEYS = {"output_dir", "seed", "num_points", "block_size", "voxel_size", "batch_size", "epochs",
               "steps_per_epoch", "lr", "k", "emb_dims", "graph_mode", "device"}
TEACHER_KEYS = {"kind", "cache_root", "split_seed", "val_fraction", "stanford2d3ds_root", "areas", "splits",
                "feature_root", "target_root", "image_size", "amp", "batch_size", "camera_convention",
                "depth_tolerance_m", "candidate_views", "patch_assignment", "aggregation", "device"}
DISTILL_KEYS = _TRAIN_KEYS | {"kind", "cache_root", "split_seed", "val_fraction", "target_root", "areas",
                              "train_split", "monitor_split", "teacher_dim"}
FINETUNE_KEYS = _TRAIN_KEYS | {"kind", "data_root", "cache_root", "split_seed", "val_fraction", "label_fraction",
                               "init_encoder", "dropout"}


def _load(path: str | Path, keys: set, kinds: set) -> dict:
    config = json.loads(Path(path).read_text())
    if set(config) != keys:
        raise ValueError(f"Config fields differ: missing={keys - set(config)}, unknown={set(config) - keys}")
    if config["kind"] not in kinds:
        raise ValueError(f"kind must be one of {sorted(kinds)}")
    config["cache_root"] = str(nas_path(config["cache_root"]))
    return config


def _check_training(config: dict) -> None:
    for key in ("num_points", "batch_size", "epochs", "steps_per_epoch", "k", "emb_dims"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["graph_mode"] != "dynamic":
        raise ValueError("the distillation baseline uses the standard dynamic graph")
    if config["num_points"] < max(config["k"], 2):
        raise ValueError("num_points must be >= k and >= 2")
    if not (config["lr"] > 0 and config["block_size"] > 0 and config["voxel_size"] >= 0):
        raise ValueError("lr/block_size must be positive; voxel_size nonnegative")
    if not isinstance(config["seed"], int) or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")


def read_teacher_config(path: str | Path) -> dict:
    optional = {"view_selection": "all", "reliability": "none", "max_views": None,
                "consistency_min_cosine": 0.5}
    return _finish_teacher(path, optional)


def _finish_teacher(path: str | Path, optional: dict) -> dict:
    raw = json.loads(Path(path).read_text())
    unknown = set(raw) - TEACHER_KEYS - set(optional)
    missing = TEACHER_KEYS - set(raw)
    if unknown or missing:
        raise ValueError(f"Config fields differ: missing={missing}, unknown={unknown}")
    for key, value in optional.items():
        raw.setdefault(key, value)
    raw["cache_root"] = str(nas_path(raw["cache_root"]))
    for key in ("stanford2d3ds_root", "feature_root", "target_root"):
        raw[key] = str(nas_path(raw[key]))
    if raw["kind"] not in {"REAL_TEACHER_TARGETS", "SYNTHETIC_SMOKE"}:
        raise ValueError("kind must be one of ['REAL_TEACHER_TARGETS', 'SYNTHETIC_SMOKE']")
    if "Area_5" in raw["areas"] or not raw["areas"]:
        raise ValueError("areas must be a nonempty list of training Areas; Area_5 stays untouched")
    if not set(raw["splits"]) <= {"train_pool", "val"}:
        raise ValueError("splits may contain only train_pool and val")
    if raw["camera_convention"] not in CAMERA_CONVENTIONS:
        raise ValueError(f"camera_convention must be one of {CAMERA_CONVENTIONS}")
    if not (math.isfinite(raw["depth_tolerance_m"]) and raw["depth_tolerance_m"] > 0):
        raise ValueError("depth_tolerance_m must be positive")
    if not isinstance(raw["split_seed"], int) or raw["split_seed"] < 0:
        raise ValueError("split_seed must be a nonnegative integer")
    raw["selection_seed"] = raw["split_seed"]
    from distillation.p2 import validate_policy
    validate_policy(raw)
    return raw


def read_distill_config(path: str | Path) -> dict:
    config = _load(path, DISTILL_KEYS, {"REAL_DISTILL", "SYNTHETIC_SMOKE"})
    config["target_root"] = str(nas_path(config["target_root"]))
    _check_training(config)
    if config["train_split"] != "train_pool" or config["monitor_split"] not in (None, "val"):
        raise ValueError("distillation trains on train_pool rooms; monitor_split is null or val")
    if "Area_5" in config["areas"]:
        raise ValueError("Area_5 stays untouched")
    return config


def read_finetune_config(path: str | Path) -> dict:
    config = _load(path, FINETUNE_KEYS, {"REAL_FINETUNE", "SYNTHETIC_SMOKE"})
    config["data_root"] = str(nas_path(config["data_root"]))
    _check_training(config)
    if config["label_fraction"] not in (0.25, 1.0):
        raise ValueError("label_fraction must be 0.25 or 1.0 (the manifest's nested subsets)")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0,1)")
    return config


def manifest_kind(config: dict) -> str:
    """Kind recorded by scripts/prepare_baseline.py for the room cache the config reads."""
    return "SYNTHETIC_SMOKE" if config["kind"] == "SYNTHETIC_SMOKE" else "REAL_SCRATCH"


def _git(*args) -> str:
    proc = subprocess.run(["git", *args], cwd=REPO, capture_output=True)
    if proc.returncode != 0:
        return "unavailable"
    return proc.stdout.decode("utf-8", errors="replace").strip()


def write_provenance(out: Path, config_path: Path, config: dict, extra: dict | None = None) -> dict:
    """Effective config, source config copy, code hashes and environment for one run directory."""
    write_json(out / "config.json", config)
    (out / "source_config.json").write_text(Path(config_path).read_text())
    sources = sorted(list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").glob("*.py")))
    provenance = {
        "kind": config["kind"], "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "git_head": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current"),
        "git_status": _git("status", "--porcelain"),
        "git_diff_sha256": hashlib.sha256(_git("diff", "HEAD").encode()).hexdigest(),
        "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in sources},
        "config_sha256": sha256(out / "config.json"), "command": sys.argv, **(extra or {})}
    write_json(out / "provenance.json", provenance)
    return provenance


def seed_everything(seed: int, device: str) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
