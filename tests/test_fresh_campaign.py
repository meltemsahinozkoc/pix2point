import importlib.util
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def module():
    import sys
    sys.path.insert(0,str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('fresh_campaign',ROOT/'scripts/kt_fresh_campaign.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def test_all_methods_have_fresh_distillation_before_both_finetunes():
    m=module();jobs=m.definitions()
    assert sum(not j['evaluation'] for j in jobs.values())==25
    assert sum(j['evaluation'] for j in jobs.values())==18
    for method in ('baseline',*m.METHODS):
        assert jobs[method+'.distill']['stage']=='distill'
        for budget in (25,100):
            fine=f'{method}.finetune{budget}'
            assert method+'.distill' in jobs[fine]['deps']
            assert jobs[fine+'.eval_last']['deps']==[fine]
    seen=set()
    while len(seen)<len(jobs):
        ready={n for n,j in jobs.items() if n not in seen and set(j['deps'])<=seen}
        assert ready,'Campaign dependency cycle'
        seen|=ready


def test_configs_preserve_split_and_settings_with_new_encoder_lineage(tmp_path,monkeypatch):
    m=module();original=ROOT/'configs_exp/kt_full'
    shutil.copytree(original,tmp_path/'configs_exp/kt_full')
    monkeypatch.setattr(m,'REPO',tmp_path)
    monkeypatch.setattr(m,'CONFIG',tmp_path/'configs_exp/fresh')
    monkeypatch.setattr(m,'OUTPUT',tmp_path/'logs/fresh')
    m.create_configs()
    for method in ('baseline',*m.METHODS):
        for budget in (25,100):
            text=(m.CONFIG/f'{method}{budget}.env').read_text()
            assert f'full-main61549c9-{m.TAG}-area5-' in text
            assert 'full-main61549c9-area5-' not in text
            for setting in ('BATCH_SIZE=8','NPOINTS=4096','DISTILL_EPOCHS=47','SUPERVISED_EPOCHS=70','ENABLE_AMP=0'):
                assert setting in text
            if budget==100:
                encoder=next(r for r in text.splitlines() if r.startswith('DISTILLED_ENCODER='))
                assert m.TAG in encoder and 'label25-' in encoder
    amp=(m.CONFIG/'amp25.env').read_text()
    assert 'ENABLE_AMP=1' in amp and '-amp-fp16' in amp
    for key,amp_flag in [('fp32_30_25',0),('amp30_25',1)]:
        text=(m.CONFIG/(key+'.env')).read_text()
        assert 'SUPERVISED_EPOCHS=30' in text and f'ENABLE_AMP={amp_flag}' in text
        assert 'DISTILL_EPOCHS=47' in text and '-epoch30' in text
    assert '-after25' in (m.CONFIG/'baseline100_after25.env').read_text()
    for method in ('baseline', *m.METHODS):
        text=(m.CONFIG/f'{method}100_postval10.env').read_text()
        assert '-postval10"' in text and 'POST_TRAIN_VAL_INTERVAL=10' in text
        assert 'SUPERVISED_EPOCHS=70' in text and 'ENABLE_AMP=0' in text
        if method!='baseline':
            encoder=next(r for r in text.splitlines() if r.startswith('DISTILLED_ENCODER='))
            assert '-postval10' not in encoder
    ablation=(m.CONFIG/'baseline_d70_25.env').read_text()
    for setting in ('DISTILL_EPOCHS=70','SUPERVISED_EPOCHS=70','SEED=0','SUBSET_SEED=0',
                    'BATCH_SIZE=8','NPOINTS=4096','ENABLE_AMP=0'):
        assert setting in ablation
    assert '-distill70' in ablation


def test_100_waits_for_core25_final_evaluations_but_not_optional_ablation():
    m=module();jobs=m.definitions()
    phase25={n for n,j in jobs.items() if j['evaluation'] and '100' not in n and not n.startswith('baseline_d70.')}
    assert len(phase25)==10
    assert {'amp25.eval_last','fp32_30_25.eval_last','amp30_25.eval_last'}<=phase25
    for name,job in jobs.items():
        if '100' in name and not job['evaluation']:
            assert phase25<=set(job['deps'])
            assert 'baseline_d70.finetune25.eval_last' not in job['deps']
            for missing in phase25:
                complete=phase25-{missing}
                assert not set(job['deps'])<=complete


def test_100_is_eligible_when_core25_done_and_optional_ablation_still_running():
    m=module();jobs=m.definitions()
    completed={n for n,j in jobs.items() if j['evaluation'] and '100' not in n and not n.startswith('baseline_d70.')}
    completed|={n for n,j in jobs.items() if j['stage']=='distill' and not n.startswith('baseline_d70.')}
    for name,job in jobs.items():
        if '100' in name and not job['evaluation']:assert set(job['deps'])<=completed
    order=list(jobs)
    assert order.index('scratch100')<order.index('bilinear.finetune100')
    assert order.index('joint.finetune100')<order.index('patch_reliability.finetune100')


def test_ready_final_evaluation_uses_slot_before_new_long_training():
    m=module();jobs=m.definitions()
    pending=['bilinear.finetune100','baseline_d70.finetune25.eval_last','patch_reliability.finetune100']
    assert m.prioritize_evaluations(pending,jobs)==[
        'baseline_d70.finetune25.eval_last','bilinear.finetune100','patch_reliability.finetune100']


def test_all_evaluations_are_last_and_horizon_ablation_transfers_its_own_encoder():
    m=module();jobs=m.definitions()
    for name,job in jobs.items():
        if job['evaluation']:
            assert name.endswith('.eval_last') and job['checkpoint_selection']=='last'
    assert jobs['baseline_d70.finetune25']['deps']==['baseline_d70.distill']
    assert jobs['baseline_d70.distill']['config']==jobs['baseline_d70.finetune25']['config']


def test_every_100_stage_uses_new_deferred_validation_cohort():
    m=module();jobs=m.definitions()
    for name, job in jobs.items():
        if '100' in name:
            assert job['config'].endswith('100_postval10.env')
        else:
            assert 'postval10' not in job['config']


def test_adoption_requires_live_owned_process_and_same_identity(tmp_path,monkeypatch):
    import pytest
    m=module()
    monkeypatch.setattr(m,'process_identity',lambda pid:None)
    with pytest.raises(RuntimeError,match='missing process'):
        m.AdoptedProcess(123,'scratch25',m.definitions()['scratch25'])
