"""Portable JSON configuration and artifact helpers."""
import hashlib
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import time

MODEL_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DEFAULTS = dict(schema_version=1, model_repo=MODEL_REPO, model_name="dinov2_vits14",
                image_size=518, patch_size=14, feature_dim=384, depth_scale=512,
                depth_tolerance_m=0.2, chunk_points=16384, device="cuda:0",
                aggregation="average valid view features, then L2 normalize",
                storage_dtype="float16")
PATH_KEYS = ("room_cache", "registered_root", "output_root", "torch_hub", "split_path")
ARRAYS = ("xyz.npy", "rgb.npy", "labels.npy", "instance.npy")
_validation_state = ContextVar("aligned_data_validation", default=None)


@contextmanager
def validation_session():
    """Reuse unchanged-file checks within one invocation, never across runs."""
    if _validation_state.get() is not None:
        yield
        return
    token = _validation_state.set(dict(hashes={}, feature_checks={}))
    try:
        yield
    finally:
        _validation_state.reset(token)


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def sha256(path):
    path = Path(path).resolve(strict=True)
    before = _file_identity(path)
    # Recent writes can share one filesystem timestamp tick. Hash them afresh.
    cacheable = time.time_ns() - max(before[-2:]) >= 1_000_000_000
    state = _validation_state.get()
    previous = state["hashes"].get(path) if state is not None else None
    if cacheable and previous is not None and previous[0] == before:
        return previous[1]
    if state is not None:
        state["hashes"].pop(path, None)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    if _file_identity(path) != before:
        raise ValueError(f"File changed during SHA256 calculation: {path}")
    result = digest.hexdigest()
    if cacheable and state is not None:
        state["hashes"][path] = (before, result)
    return result


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)


def validate_geometry_device(device, *, check_available=False):
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError("geometry_device must be cpu, cuda or cuda:N")
    if check_available and device != "cpu":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("geometry_device requests CUDA, but CUDA is unavailable")
        if ":" in device and int(device.split(":")[1]) >= torch.cuda.device_count():
            raise ValueError(f"geometry_device index is unavailable: {device}")
    return device


def validate_teacher_batch_size(value):
    if type(value) is not int or value < 1:
        raise ValueError("teacher_batch_size must be a positive integer")
    return value


def validate_aggregation_device(device, *, check_available=False):
    if device == "auto":
        return device
    try:
        return validate_geometry_device(device, check_available=check_available)
    except ValueError as error:
        raise ValueError(f"Invalid aggregation_device: {error}") from error


def validate_config(config, base=None):
    """Resolve paths relative to the config file, or cwd for a Python dict."""
    config = {**DEFAULTS, **config}
    for name in ("room_id", "room_cache", "registered_root", "output_root", "torch_hub"):
        if not isinstance(config.get(name), str) or not config[name]:
            raise ValueError(f"Missing nonempty config field: {name}")
    if not re.fullmatch(r"Area_[1-6]/[A-Za-z0-9][A-Za-z0-9_-]*", config["room_id"]):
        raise ValueError("room_id must name one room, for example Area_3/office_10")
    base = Path(base or Path.cwd())
    for name in PATH_KEYS:
        if config.get(name) is not None:
            if not isinstance(config[name], str) or not config[name]:
                raise ValueError(f"{name} must be a nonempty path")
            path = os.path.expandvars(os.path.expanduser(config[name]))
            if re.search(r"\$\{?\w+", path):
                raise ValueError(f"Unresolved environment variable in {name}: {path}")
            path = Path(path)
            config[name] = str((base / path).resolve() if not path.is_absolute() else path.resolve())
    for name in ("schema_version", "image_size", "patch_size", "feature_dim", "chunk_points"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["schema_version"] != 1:
        raise ValueError("Unsupported config schema_version")
    if config["model_name"] != "dinov2_vits14" or config["model_repo"] != MODEL_REPO:
        raise ValueError("This cache contract uses the pinned official dinov2_vits14 model")
    if config["patch_size"] != 14 or config["feature_dim"] != 384 or config["image_size"] % 14:
        raise ValueError("DINOv2-S requires patch_size=14, feature_dim=384 and image_size divisible by 14")
    if config["depth_scale"] != 512:
        raise ValueError("Stanford2D3DS depth_scale must be 512")
    tolerance = config["depth_tolerance_m"]
    if isinstance(tolerance, bool) or not isinstance(tolerance, (float, int)) or not 0 < tolerance < float("inf"):
        raise ValueError("depth_tolerance_m must be positive and finite")
    if config["storage_dtype"] != "float16" or config["aggregation"] != DEFAULTS["aggregation"]:
        raise ValueError("Use float16 storage and mean-then-L2 aggregation")
    if not isinstance(config["device"], str) or not config["device"]:
        raise ValueError("device must be a PyTorch device string")
    # Keep absent CPU defaults out of legacy configuration receipts.
    validate_geometry_device(config.get("geometry_device", "cpu"))
    validate_teacher_batch_size(config.get("teacher_batch_size", 1))
    validate_aggregation_device(config.get("aggregation_device", "cpu"))
    output = Path(config["output_root"])
    for name in ("room_cache", "registered_root", "torch_hub"):
        source = Path(config[name])
        if output == source or output in source.parents:
            raise ValueError(f"output_root must not contain or equal {name}")
    return config


def load_config(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Config must be a JSON object")
    return validate_config(value, path.parent)
