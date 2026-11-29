import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ditr_dgcnn.validation_policy import checkpoint_epochs, supervised_hooks
import ditr_dgcnn.deferred_validation as module


def test_schedule_preserves_final_epoch_and_encoder_transfer():
    assert checkpoint_epochs(70,10)==[10,20,30,40,50,60,70]
    assert checkpoint_epochs(73,10)==[10,20,30,40,50,60,70,73]
    with pytest.raises(ValueError):checkpoint_epochs(70,0)
    with pytest.raises(ValueError):checkpoint_epochs(70,71)
    hooks=supervised_hooks(10,transfer=True,encoder_path='/encoder.pth')
    assert hooks[1]==dict(type='CachedEncoderLoader',path='/encoder.pth')
    assert hooks[-2:]==[dict(type='DeferredSemSegEvaluator',interval=10),dict(type='CheckpointSaver',save_freq=10)]


@pytest.fixture
def deferred(tmp_path,monkeypatch):
    # Use a test-local evaluation lock, never the live campaign lock.
    monkeypatch.setattr(module,'__file__',str(tmp_path/'repo/src/ditr_dgcnn/deferred_validation.py'))
    model=torch.nn.Linear(1,1,bias=False)
    root=tmp_path/'run';(root/'model').mkdir(parents=True)
    for epoch in range(10,71,10):
        with torch.no_grad():model.weight.fill_(epoch)
        checkpoint={'epoch':epoch,'state_dict':model.state_dict()}
        torch.save(checkpoint,root/f'model/epoch_{epoch}.pth')
    torch.save(checkpoint,root/'model/model_last.pth')
    class Storage:
        def __init__(self):self.values=[];self.resets=0
        def reset_histories(self):self.values.clear();self.resets+=1
    trainer=SimpleNamespace(model=model,epoch=69,max_epoch=70,val_loader=None,
        cfg=SimpleNamespace(save_path=str(root),evaluate=False),storage=Storage(),
        comm_info={},logger=SimpleNamespace(info=lambda *a:None))
    built=[]
    def build_loader():
        assert trainer.epoch==69 and trainer.cfg.evaluate
        built.append(True)
        return ['fixed validation samples']
    trainer.build_val_loader=build_loader
    hook=module.DeferredSemSegEvaluator(interval=10);hook.trainer=trainer
    seen=[]
    def evaluate(self):
        assert not self.trainer.storage.values,'metrics accumulated across checkpoints'
        epoch=self.trainer.epoch+1
        assert float(self.trainer.model.weight)==epoch
        self.trainer.storage.values.append(epoch)
        self.trainer.comm_info.update(current_metric_name='mIoU',current_metric_value=epoch/100)
        seen.append(epoch)
    monkeypatch.setattr(module.DeferredSemSegEvaluator,'eval',evaluate)
    return hook,trainer,root,seen,built


def test_no_validation_until_training_finishes_then_independent_metrics_and_final_restored(deferred):
    hook,trainer,root,seen,built=deferred
    final=root/'model/model_last.pth';before=hashlib.sha256(final.read_bytes()).hexdigest()
    hook.before_train()
    for epoch in range(70):
        trainer.epoch=epoch;hook.after_epoch()
    assert seen==built==[]
    hook.after_train()
    assert seen==[10,20,30,40,50,60,70] and len(built)==1
    assert trainer.epoch==69 and float(trainer.model.weight)==70
    assert trainer.model.training and trainer.cfg.evaluate is False and trainer.val_loader is None
    assert hashlib.sha256(final.read_bytes()).hexdigest()==before
    result=json.loads((root/'deferred-validation.json').read_text())
    assert result['status']=='COMPLETE' and result['checkpoint_selection']=='last'
    assert [r['value'] for r in result['epochs']]==[.1,.2,.3,.4,.5,.6,.7]
    assert not (root/'model/model_best.pth').exists()


def test_rejects_partial_final_checkpoint_before_validation(deferred):
    hook,trainer,root,seen,built=deferred
    torch.save(dict(epoch=69,state_dict=trainer.model.state_dict()),root/'model/model_last.pth')
    with pytest.raises(ValueError,match='final epoch'):hook.after_train()
    assert seen==built==[]


def test_wrong_intermediate_checkpoint_fails_and_restores_final_weights(deferred):
    hook,trainer,root,seen,built=deferred
    torch.save(dict(epoch=19,state_dict=trainer.model.state_dict()),root/'model/epoch_20.pth')
    with pytest.raises(ValueError,match='epoch mismatch'):hook.after_train()
    assert seen==[10] and float(trainer.model.weight)==70
    assert trainer.epoch==69 and trainer.cfg.evaluate is False and trainer.val_loader is None
    assert json.loads((root/'deferred-validation.json').read_text())['status']=='RUNNING'
