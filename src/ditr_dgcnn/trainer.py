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
        super().__init__(cfg)

    def run_step(self):
        inputs = self.comm_info["input_dict"]
        if _unwrap(self.model).is_distillation:
            valid = inputs["valid_mask"]
            if valid.dtype != torch.bool or valid.ndim != 1 or len(valid) != len(inputs["feat"]):
                raise ValueError("valid_mask must be a bool mask over flat input points")
            if not bool(valid.any()):
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped_batches += 1
                device = next(self.model.parameters()).device
                self.comm_info["model_output_dict"] = {
                    "loss": torch.zeros((), device=device),
                    "valid_points": torch.zeros((), device=device),
                    "skipped_batch": torch.ones((), device=device),
                }
                return
        super().run_step()
        output = self.comm_info["model_output_dict"]
        output["skipped_batch"] = output["loss"].new_zeros(())
