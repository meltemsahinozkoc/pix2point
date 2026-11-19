"""Final-study hooks around the shared official lifecycle."""
import json
import random
import numpy as np
from pathlib import Path
import torch
from pointcept.engines.hooks import HookBase
from pointcept.engines.hooks.builder import HOOKS
from pointcept.engines.hooks.misc import CheckpointSaver, CheckpointLoader
from .evaluation import evaluate
from .data import S3DISRoomFragments


@HOOKS.register_module()
class FullRoomEvaluator(HookBase):
    def after_epoch(self):
        cfg = self.trainer.cfg
        dataset = S3DISRoomFragments(**{k:v for k,v in cfg.data.test.items() if k!='type'})
        role = 'area5_validation' if isinstance(cfg.final_contract['protocol'], dict) and cfg.final_contract['protocol'].get('name')=='s3dis-area-holdout' else 'legacy_validation'
        result = evaluate(self.trainer.model,dataset,contract=cfg.final_contract,role=role)
        self.trainer.comm_info['full_room_metrics'] = {k: result[k] for k in ('miou_13', 'overall_accuracy', 'evaluated_points')}
        result['epoch'] = self.trainer.epoch+1
        with (Path(cfg.save_path)/(role+'.jsonl')).open('a') as stream:
            stream.write(json.dumps(result)+'\n')
        self.trainer.comm_info.update(current_metric_value=result['miou_13'],current_metric_name=role+'_miou_13')
        self.trainer.logger.info('Full-room %s mIoU: %.6f',role,result['miou_13'])


@HOOKS.register_module()
class FinalCheckpointSaver(CheckpointSaver):
    def after_epoch(self):
        super().after_epoch()
        root = Path(self.trainer.cfg.save_path)/'model'
        for name in ('model_last.pth','model_best.pth'):
            path = root/name
            if not path.exists():
                continue
            state = torch.load(path,map_location='cpu',weights_only=False)
            if state['epoch'] != self.trainer.epoch+1:
                continue
            state['final_contract'] = json.loads(json.dumps(self.trainer.cfg.final_contract))
            state['tracking_run_id'] = getattr(self.trainer.cfg, 'tracking_run_id', None)
            state['counters'] = self.trainer.final_counters
            state['python_rng'] = random.getstate()
            numpy_rng = np.random.get_state()
            state['numpy_rng'] = [numpy_rng[0],numpy_rng[1].tolist(),*numpy_rng[2:]]
            state['torch_rng'] = torch.get_rng_state()
            state['cuda_rng'] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            temporary = path.with_suffix('.tmp')
            torch.save(state,temporary); temporary.replace(path)
        with (root.parent/'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(epoch=self.trainer.epoch+1,**self.trainer.final_counters))+'\n')


@HOOKS.register_module()
class FinalCheckpointLoader(CheckpointLoader):
    def before_train(self):
        cfg = self.trainer.cfg
        if cfg.resume:
            state = torch.load(cfg.weight,map_location='cpu',weights_only=False)
            if state.get('tracking_run_id') != getattr(cfg, 'tracking_run_id', None):
                raise ValueError('Checkpoint belongs to a different tracking run')
            if state.get('final_contract') != dict(cfg.final_contract):
                raise ValueError('Incompatible full-checkpoint resume contract')
        super().before_train()
        if cfg.resume:
            self.trainer.final_counters = state['counters']
            random.setstate(state['python_rng'])
            nr = state['numpy_rng']
            np.random.set_state((nr[0],np.asarray(nr[1],dtype=np.uint32),*nr[2:]))
            torch.set_rng_state(state['torch_rng'])
            if state['cuda_rng']:
                torch.cuda.set_rng_state_all(state['cuda_rng'])


@HOOKS.register_module()
class FinalTrackingMetrics(HookBase):
    """Log numeric outputs after the actual update and full-room selection."""
    def after_step(self):
        from .tracking import active_phase
        run, summary = active_phase.get()
        t = self.trainer
        values = t.comm_info['model_output_dict']
        keys = ('loss', 'dino_loss', 'geometry_loss', 'skipped_batch')
        row = {f'train/{key}': float(values[key].detach()) for key in keys if key in values}
        summary.update(row)
        run.log(dict(row, epoch=t.epoch + 1, learning_rate=t.optimizer.param_groups[0]['lr'],
                     **t.final_counters))

    def after_epoch(self):
        if self.trainer.cfg.evaluate:
            from .tracking import active_phase
            run, _ = active_phase.get()
            result = self.trainer.comm_info['full_room_metrics']
            run.log({**{f'selection/{k}': v for k, v in result.items()},
                           'epoch': self.trainer.epoch + 1, 'selection/best_miou_13': self.trainer.best_metric_value})
