import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]


def module(name):
    sys.path.insert(0,str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def assets(tmp_path,epoch=70,seed=0):
    root=tmp_path/'scratch';model=root/'model';model.mkdir(parents=True)
    checkpoint=model/'model_last.pth';torch.save({'epoch':epoch,'state_dict':{'weight':torch.ones(1)}},checkpoint)
    (root/'pipeline-settings.json').write_text(json.dumps({'stage':'scratch','settings':{'epochs':70,'SEED':seed}}))
    (root/'run_manifest.json').write_text(json.dumps({'seed':seed}))
    return checkpoint


def test_final_checkpoint_reports_actual_epoch_seed_and_digest(tmp_path):
    m=module('kt_final_checkpoint');checkpoint=assets(tmp_path)
    result=m.verify_final_checkpoint(checkpoint,70,0,'scratch')
    assert result['epoch']==70 and result['seed']==0 and result['checkpoint_selection']=='last'
    import hashlib
    assert result['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def test_partial_checkpoint_is_never_treated_as_final(tmp_path):
    m=module('kt_final_checkpoint');checkpoint=assets(tmp_path,epoch=29)
    with pytest.raises(ValueError,match='incomplete'):m.verify_final_checkpoint(checkpoint,70,0,'scratch')


def test_seed_and_training_horizon_mismatch_are_rejected(tmp_path):
    m=module('kt_final_checkpoint');checkpoint=assets(tmp_path,seed=1)
    with pytest.raises(ValueError,match='seed differs'):m.verify_final_checkpoint(checkpoint,70,0,'scratch')
    with pytest.raises(ValueError,match='epoch differs'):m.verify_final_checkpoint(checkpoint,30,1,'scratch')


def test_best_checkpoint_is_not_allowed_in_final_evaluation(tmp_path):
    m=module('kt_final_checkpoint');checkpoint=assets(tmp_path)
    best=checkpoint.with_name('model_best.pth');checkpoint.rename(best)
    with pytest.raises(ValueError,match='model_last'):m.verify_final_checkpoint(best,70,0,'scratch')


@pytest.mark.parametrize('stage',['scratch','finetune'])
def test_final_evaluation_preserves_previous_best_outputs_and_uses_last(tmp_path,stage):
    m=module('kt_run_stage');key='SCRATCH_CHECKPOINT' if stage=='scratch' else 'FINETUNE_CHECKPOINT'
    evaluation='evaluate-'+stage
    output=tmp_path/(evaluation+'-test');output.mkdir();(output/'metrics.json').write_text('old best result')
    pipeline=SimpleNamespace(outputs={stage:tmp_path/stage,evaluation:output},paths={key:tmp_path/'model_best.pth'})
    result=m.select_final_evaluation(pipeline,evaluation)
    assert result==tmp_path/stage/'model/model_last.pth'
    assert pipeline.paths[key]==result
    assert pipeline.outputs[evaluation].name==evaluation+'-test-last'
    assert (output/'metrics.json').read_text()=='old best result'
