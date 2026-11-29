"""Evaluate saved epochs only after the complete training trajectory finishes."""
import fcntl
import json
from pathlib import Path
import time

import torch
from pointcept.engines.hooks.builder import HOOKS
from pointcept.engines.hooks.evaluator import SemSegEvaluator
from .validation_policy import checkpoint_epochs


@HOOKS.register_module()
class DeferredSemSegEvaluator(SemSegEvaluator):
    def __init__(self, interval=10):
        self.interval = interval

    def before_train(self):
        checkpoint_epochs(self.trainer.max_epoch, self.interval)
        if self.trainer.cfg.evaluate:
            raise ValueError('Deferred validation requires evaluate=False during training')
        self.trainer.logger.info(
            f'Validation deferred until all {self.trainer.max_epoch} epochs finish; '
            f'saved-epoch interval={self.interval}; final selection remains model_last.pth')

    def after_epoch(self):
        # Do not build/iterate a validation loader or consume validation RNG here.
        pass

    def after_train(self):
        trainer = self.trainer
        epochs = checkpoint_epochs(trainer.max_epoch, self.interval)
        root = Path(trainer.cfg.save_path)
        final_path = root / 'model/model_last.pth'
        final = torch.load(final_path, map_location='cpu', weights_only=False)
        if final['epoch'] != trainer.max_epoch:
            raise ValueError('Deferred validation cannot start before the final epoch')
        original_epoch, original_mode = trainer.epoch, trainer.model.training
        original_evaluate, original_loader = trainer.cfg.evaluate, trainer.val_loader
        lock_path = Path(__file__).resolve().parents[2] / 'logs/full-evaluation.lock'
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        result = dict(status='RUNNING', policy='post-training-every-10' if self.interval == 10
                      else 'post-training', interval=self.interval, total_epochs=trainer.max_epoch,
                      checkpoint_selection='last', validation_precision='FP32',
                      epochs=[], started=time.time())
        output = root / 'deferred-validation.json'

        def save():
            tmp = output.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(result, indent=2) + '\n')
            tmp.replace(output)

        save()
        trainer.logger.info('Training complete; waiting for serialized saved-checkpoint validation')
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                trainer.cfg.evaluate = True
                trainer.val_loader = trainer.build_val_loader()
                for epoch in epochs:
                    checkpoint_path = final_path if epoch == trainer.max_epoch else root / f'model/epoch_{epoch}.pth'
                    checkpoint = final if epoch == trainer.max_epoch else torch.load(
                        checkpoint_path, map_location='cpu', weights_only=False)
                    if checkpoint['epoch'] != epoch:
                        raise ValueError(f'Checkpoint epoch mismatch: {checkpoint_path}')
                    trainer.model.load_state_dict(checkpoint['state_dict'], strict=True)
                    trainer.epoch = epoch - 1
                    trainer.storage.reset_histories()
                    trainer.logger.info(f'Deferred validation: epoch {epoch}/{trainer.max_epoch}; {checkpoint_path}')
                    started = time.perf_counter()
                    self.eval()
                    row = dict(epoch=epoch, checkpoint=str(checkpoint_path),
                               metric=trainer.comm_info['current_metric_name'],
                               value=float(trainer.comm_info['current_metric_value']),
                               seconds=time.perf_counter()-started)
                    result['epochs'].append(row)
                    save()
                result.update(status='COMPLETE', ended=time.time())
                save()
            finally:
                # Keep the live model and the final checkpoint at the final epoch.
                trainer.model.load_state_dict(final['state_dict'], strict=True)
                trainer.model.train(original_mode)
                trainer.epoch = original_epoch
                trainer.cfg.evaluate, trainer.val_loader = original_evaluate, original_loader
                trainer.storage.reset_histories()
        trainer.logger.info('Deferred validation complete; model_last.pth remains the final benchmark checkpoint')
