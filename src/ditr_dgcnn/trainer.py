"""Single-GPU extension retaining the official Pointcept training lifecycle."""
import torch
import pointcept.utils.comm as comm
from pointcept.engines.train import Trainer, TRAINERS


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


@TRAINERS.register_module()
class CachedTrainer(Trainer):
    def __init__(self, cfg):
        if comm.get_world_size() != 1:
            raise ValueError("CachedTrainer currently supports one GPU")
        if cfg.mix_prob != 0:
            raise ValueError("CachedTrainer requires mix_prob=0 to preserve sample offsets")
        self.skipped_batches = 0
        self.final_counters = dict(attempted_updates=0, effective_updates=0, skipped_batches=0,
                                   samples=0, points=0, valid_dino=0, valid_geometry=0)
        super().__init__(cfg)

    def build_val_loader(self):
        if getattr(self.cfg, "full_room_validation", False):
            return None  # FullRoomEvaluator iterates deterministic room fragments.
        return super().build_val_loader()

    def before_train(self):
        super().before_train()
        if (self.cfg.resume and self.start_epoch > 0
                and getattr(self.train_loader.dataset, "deterministic_epoch", False)):
            # Restarting workers draws a base seed that persistent workers would
            # not draw. Keep that extra draw out of sampler/model RNG state.
            self.train_loader.generator = torch.Generator()
            self.train_loader.generator.set_state(torch.get_rng_state())
        if hasattr(self.train_loader.dataset, "set_epoch"):
            self.train_loader.dataset.set_epoch(self.start_epoch)

    def after_epoch(self):
        super().after_epoch()
        if hasattr(self.train_loader.dataset, "set_epoch"):
            self.train_loader.dataset.set_epoch(self.epoch + 1)

    def before_epoch(self):
        dataset = self.train_loader.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(self.epoch)
        super().before_epoch()

    def run_step(self):
        inputs = self.comm_info["input_dict"]
        counters = getattr(self, "final_counters", None)
        if counters is not None:
            counters["attempted_updates"] += 1
            counters["samples"] += len(inputs["offset"])
            counters["points"] += len(inputs["feat"])
        if _unwrap(self.model).is_distillation:
            from .objectives import supervision_counts
            weights = getattr(_unwrap(self.model), "objective_weights", {"valid_mask": 1.})
            counts = supervision_counts(inputs, weights)
            if counters is not None:
                counters["valid_dino"] += counts.get("valid_mask",0)
                counters["valid_geometry"] += counts.get("normal_valid",0)
            if not any(counts.values()):
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped_batches += 1
                if counters is not None:
                    counters["skipped_batches"] += 1
                device = next(self.model.parameters()).device
                self.comm_info["model_output_dict"] = {
                    "loss": torch.zeros((), device=device),
                    "valid_points": torch.zeros((), device=device),
                    "skipped_batch": torch.ones((), device=device),
                }
                return
        previous_step = self.scheduler.last_epoch if counters is not None else None
        super().run_step()
        if counters is not None and self.scheduler.last_epoch > previous_step:
            counters["effective_updates"] += 1
        output = self.comm_info["model_output_dict"]
        output["skipped_batch"] = output["loss"].new_zeros(())
