"""Strict encoder transfer alongside official full training checkpoints."""
from pathlib import Path
import hashlib
import json
import torch
from pointcept.engines.hooks import HookBase
from pointcept.engines.hooks.builder import HOOKS
from ._vendor.models import save_encoder, load_encoder


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _adapter(model):
    return model.module if hasattr(model, "module") else model


def save_encoder_checkpoint(model, path, **metadata):
    adapter = _adapter(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if metadata.get("final_contract") is not None:
        metadata["final_contract"] = json.loads(json.dumps(metadata["final_contract"]))
    save_encoder(adapter.student, temporary, **metadata)
    temporary.replace(path)
    return path


def load_encoder_checkpoint(model, path):
    """Validate architecture, transfer every encoder tensor, preserve the head."""
    student = _adapter(model).student
    head_before = {k: v.detach().clone() for k, v in student.state_dict().items() if not k.startswith("encoder.")}
    checkpoint = load_encoder(student, path, map_location="cpu")
    for key, value in student.encoder.state_dict().items():
        if not torch.equal(value.detach().cpu(), checkpoint["encoder"][key].cpu()):
            raise RuntimeError(f"Encoder transfer mismatch: {key}")
    for key, value in head_before.items():
        if not torch.equal(student.state_dict()[key], value):
            raise RuntimeError(f"Encoder transfer changed student head: {key}")
    return checkpoint


@HOOKS.register_module()
class CachedEncoderSaver(HookBase):
    def __init__(self, filename="encoder_last.pth"):
        self.filename = filename

    def after_epoch(self):
        path = Path(self.trainer.cfg.save_path) / "model" / self.filename
        save_encoder_checkpoint(self.trainer.model, path, epoch=self.trainer.epoch + 1,
                                model_type=type(_adapter(self.trainer.model)).__name__,
                                final_contract=dict(self.trainer.cfg.final_contract) if hasattr(self.trainer.cfg, "final_contract") else None)
        self.trainer.logger.info(f"Saved encoder checkpoint: {path}")


@HOOKS.register_module()
class CachedEncoderLoader(HookBase):
    def __init__(self, path, expected_sha256=None):
        self.path = path
        self.expected_sha256 = expected_sha256

    def before_train(self):
        if self.trainer.cfg.resume:
            self.trainer.logger.info("Full checkpoint resume takes precedence over encoder transfer")
            return
        if not self.path or not Path(self.path).is_file():
            raise FileNotFoundError("CachedEncoderLoader requires an existing encoder checkpoint unless resuming")
        digest = _sha256(self.path)
        if self.expected_sha256 is not None and digest != self.expected_sha256.lower():
            raise ValueError("Encoder checkpoint SHA256 does not match expected_sha256")
        if hasattr(self.trainer.cfg, "final_contract"):
            candidate = torch.load(self.path, map_location="cpu", weights_only=True)
            validate_encoder_contract(candidate.get("meta", {}).get("final_contract"), dict(self.trainer.cfg.final_contract))
        checkpoint = load_encoder_checkpoint(self.trainer.model, self.path)
        if _sha256(self.path) != digest:
            raise ValueError("Encoder checkpoint changed during transfer")
        student = _adapter(self.trainer.model).student
        receipt = {
            "status": "PASS", "source_checkpoint": str(Path(self.path).resolve()),
            "checkpoint_sha256": digest, "encoder_config": checkpoint["encoder_config"],
            "encoder_state_tensors": len(checkpoint["encoder"]),
            "encoder_parameter_tensors": len(dict(student.encoder.named_parameters())),
            "encoder_buffer_tensors": len(dict(student.encoder.named_buffers())),
            "encoder_tensors_and_buffers_equal": True,
            "classifier_unchanged": hasattr(student, "classifier"),
            "head_unchanged": True,
            "pretraining_contract": checkpoint.get("meta", {}).get("final_contract"),
        }
        if getattr(self.trainer.cfg, "tracking_parent_run_id", None):
            receipt["pretrain_run_id"] = self.trainer.cfg.tracking_parent_run_id
        path = Path(self.trainer.cfg.save_path) / "encoder_transfer.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(path)
        self.trainer.logger.info(f"Transferred encoder from {self.path}: {len(checkpoint['encoder'])} tensors; classifier unchanged; receipt {path}")


def validate_encoder_contract(source, target):
    if not source or source.get("stage") != "pretrain":
        raise ValueError("Final fine-tuning requires a provenance-bearing pretrained encoder")
    source_protocol, target_protocol = source.get("protocol"), target.get("protocol")
    if isinstance(source_protocol, dict) and isinstance(target_protocol, dict):
        source_protocol = {k:v for k,v in source_protocol.items() if k != "label_budget"}
        target_protocol = {k:v for k,v in target_protocol.items() if k != "label_budget"}
    if source_protocol != target_protocol:
        raise ValueError("Encoder protocol mismatch: protocol")
    for key in ("split_train", "pretrain_rooms", "benchmark", "condition", "backbone", "seed", "inputs", "study_sha256"):
        if source.get(key) != target.get(key):
            raise ValueError(f"Encoder protocol mismatch: {key}")
    source_rooms = source.get("cache_identities", {}).get("sources", {})
    target_rooms = target.get("cache_identities", {}).get("sources", {})
    for room in source_rooms.keys() & target_rooms.keys():
        if source_rooms[room] != target_rooms[room]:
            raise ValueError(f"Encoder source identity mismatch: {room}")
