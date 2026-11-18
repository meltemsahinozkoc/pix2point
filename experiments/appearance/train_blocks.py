"""Keep block sampling and initialization matched across the four training arms."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pointcept.datasets.builder import DATASETS
from pointcept.engines.hooks import HookBase
from pointcept.engines.hooks.builder import HOOKS

from ditr_dgcnn.data import CachedS3DISBlocks


def augmented_features(features, seed, sample_seed, index):
    rng = np.random.default_rng(np.random.SeedSequence([seed, sample_seed, index, 0x415050]))
    if rng.random() >= .8:
        return features, False
    gains = rng.uniform(.8, 1.2, size=3).astype(np.float32)
    brightness = np.float32(rng.uniform(-.1, .1))
    result = features.clone()
    result[:, 3:] = torch.from_numpy(np.clip(features[:, 3:].numpy() * gains + brightness, 0., 1.))
    return result, True


@DATASETS.register_module()
class AppearanceBlocks(CachedS3DISBlocks):
    def __init__(self, augmentation, **kwargs):
        super().__init__(**kwargs)
        if self.phase != "finetune" or augmentation not in ("on", "off"):
            raise ValueError("AppearanceBlocks requires supervised training and augmentation on/off")
        self.augmentation = augmentation

    def _sample_seed(self, index):
        self.block_seed = super()._sample_seed(index)
        return self.block_seed

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        # Hash before augmenting so paired runs can check the same raw block and sample order.
        digest = hashlib.sha256(f"{sample['room_id']}|{self.block_seed}|{index}".encode())
        for name in ("point_ids", "coord", "feat", "segment"):
            digest.update(sample[name].numpy().tobytes())
        sample["appearance_identity"] = torch.from_numpy(np.frombuffer(digest.digest(), dtype=np.uint8).copy())
        sample["appearance_seed"] = torch.tensor([self.block_seed], dtype=torch.int64)
        applied = False
        if self.augmentation == "on":
            sample["feat"], applied = augmented_features(sample["feat"], self.seed, self.block_seed, index)
        sample["appearance_applied"] = torch.tensor([applied], dtype=torch.uint8)
        return sample


def state_digest(tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.dtype}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


@HOOKS.register_module()
class AppearanceAudit(HookBase):
    def before_train(self):
        self.output = Path(self.trainer.cfg.save_path)
        model = self.trainer.model
        state = (model.module if hasattr(model, "module") else model).state_dict()
        initial = dict(encoder_sha256=state_digest({k: v for k, v in state.items() if ".encoder." in k}),
                       head_sha256=state_digest({k: v for k, v in state.items() if ".encoder." not in k}))
        (self.output / "appearance_initial.json").write_text(json.dumps(initial, indent=2) + "\n")

    def before_epoch(self):
        self.samples = self.applied = 0
        self.loss_sum = self.points = 0
        self.sample_hash = hashlib.sha256()
        self.seed_hash = hashlib.sha256()

    def before_step(self):
        sample = self.trainer.comm_info["input_dict"]
        seeds = sample["appearance_seed"].numpy()
        self.samples += len(seeds)
        self.applied += int(sample["appearance_applied"].sum())
        self.sample_hash.update(sample["appearance_identity"].numpy().tobytes())
        self.seed_hash.update(seeds.tobytes())

    def after_step(self):
        loss = self.trainer.comm_info["model_output_dict"]["loss"].detach()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss")
        points = len(self.trainer.comm_info["input_dict"]["feat"])
        self.loss_sum += loss.item() * points
        self.points += points

    def after_epoch(self):
        row = dict(epoch=self.trainer.epoch + 1, optimizer_updates=self.trainer.scheduler.last_epoch,
                   train_loss=self.loss_sum / self.points, learning_rate=self.trainer.optimizer.param_groups[0]["lr"],
                   validation_value=float(self.trainer.comm_info["current_metric_value"]),
                   samples=self.samples, augmented_samples=self.applied,
                   sample_sequence_sha256=self.sample_hash.hexdigest(),
                   sample_seed_sequence_sha256=self.seed_hash.hexdigest())
        with (self.output / "learning_curve.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
