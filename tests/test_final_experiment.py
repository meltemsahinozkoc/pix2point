"""Synthetic evidence for the final protocol; no real data or weights."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ditr_dgcnn.splits import load_split,room_hash,CLASS_NAMES
from ditr_dgcnn.geometry import NormalSettings,estimate_normals,prepare_geometry,GeometryCache
from ditr_dgcnn.objectives import normal_loss
from ditr_dgcnn.model import CachedDGCNNDistiller,CachedDGCNNSegmentor
from ditr_dgcnn.trainer import CachedTrainer
from ditr_dgcnn.checkpoint import validate_encoder_contract
from ditr_dgcnn.final_config import ROOT,load_study,resolve,preflight,contract,plan,TEACHER_POLICY,TEACHER_METADATA
from ditr_dgcnn.final import main,runtime_config
from ditr_dgcnn.evaluation import evaluate,infer_room,metrics,confusion_matrix
from ditr_dgcnn.data import CachedS3DISBlocks,S3DISRoomFragments
from ditr_dgcnn.cache import sha256
from ditr_dgcnn.diagnostics import ROOM,display_ids,load_predictions,visualize
from test_cached_ditr_data import write_teacher


def write_room(root,room):
    path=root/'rooms'/room;path.mkdir(parents=True)
    x,y=np.meshgrid(np.linspace(0,.1,7),np.linspace(0,.1,7))
    xyz=np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],1).astype(np.float32)
    arrays=dict(xyz=xyz,rgb=np.full(xyz.shape,127,np.uint8),labels=np.arange(len(xyz),dtype=np.int64)%13,instance=np.arange(len(xyz),dtype=np.int32))
    for name,array in arrays.items():np.save(path/(name+'.npy'),array)
    (path/'metadata.json').write_text(json.dumps(dict(num_points=len(xyz),source=dict(room_id=room),class_names=CLASS_NAMES,
        cache_sha256={name+'.npy':sha256(path/(name+'.npy')) for name in arrays})))
    return path


@pytest.fixture
def fixture(tmp_path):
    source=tmp_path/'source';train=ROOM;val='Area_5/office_1'
    room=write_room(source,train);write_room(source,val)
    manifest=dict(train_pool=[train],distill_train=[train],labeled_train=[train],val=[val],test=[],class_names=CLASS_NAMES)
    split=tmp_path/'split.json';split.write_text(json.dumps(manifest))
    teacher=write_teacher(tmp_path/'teacher',room,train)
    metadata=json.loads((teacher/'metadata.json').read_text());metadata['config']=TEACHER_POLICY
    metadata['teacher']=dict(TEACHER_METADATA,checkpoint_sha256='0'*64)
    (teacher/'views.json').write_text('[]')
    metadata['views_sha256']=sha256(teacher/'views.json')
    (teacher/'metadata.json').write_text(json.dumps(metadata))
    verification=dict(status='PASS',room_id=train,metadata_sha256=sha256(teacher/'metadata.json'))
    (teacher/'verification.json').write_text(json.dumps(verification))
    index=tmp_path/'index.json';index.write_text(json.dumps(dict(rooms=[dict(room_id=train,root=str(teacher),status='VERIFIED',metadata_sha256=sha256(teacher/'metadata.json'),verification_sha256=sha256(teacher/'verification.json'))])))
    study=load_study();study.update(npoints=8,k=4,emb_dims=32,batch_size=2,samples_per_epoch=4,pretrain_epochs=1,supervised_epochs=1)
    study_path=tmp_path/'study.json';study_path.write_text(json.dumps(study))
    geometry=tmp_path/'geometry'
    prepare_geometry(room, geometry/train, train, manifest['distill_train'], NormalSettings(**study['normal_settings']))
    return dict(root=tmp_path,source=source,room=room,split=split,study=study,study_path=study_path,geometry=geometry,index=index)


def batch(geometry=True,dino=True):
    torch.manual_seed(5)
    return dict(feat=torch.randn(16,6),offset=torch.tensor([8,16]),teacher_features=torch.randn(16,384),
                valid_mask=torch.full((16,),dino),normals=torch.tensor([[0.,0.,1.]]).repeat(16,1),normal_valid=torch.full((16,),geometry),segment=torch.arange(16)%13)


def trainer(model,data):
    t=object.__new__(CachedTrainer);t.model=model;t.skipped_batches=0
    t.optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
    t.scheduler=torch.optim.lr_scheduler.StepLR(t.optimizer,1)
    t.cfg=SimpleNamespace(enable_amp=False,clip_grad=1.,empty_cache=False)
    t.comm_info=dict(input_dict=data)
    t.final_counters=dict(attempted_updates=0,effective_updates=0,skipped_batches=0,samples=0,points=0,valid_dino=0,valid_geometry=0)
    return t


def cpu_step(t):
    # The unchanged official run_step hard-codes cuda(). Only device transport
    # is patched; forward/backward, clipping, optimizer and scheduler are real.
    with patch.object(torch.Tensor,'cuda',lambda self,**kw:self):t.run_step()


def test_plane_rotation_translation_and_degenerate_normals():
    x,y=np.meshgrid(np.linspace(-.05,.05,9),np.linspace(-.05,.05,9));xyz=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    n,v,r=estimate_normals(xyz);assert v.all();np.testing.assert_allclose(np.abs(n[:,2]),1)
    angle=.6;rotation=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    rotated,valid,_=estimate_normals(xyz@rotation.T+3)
    assert valid.all();np.testing.assert_allclose(np.abs(rotated@rotation[:,2]),1,atol=1e-6)
    for bad in (np.zeros((20,3)),np.c_[np.arange(20)*.001,np.zeros((20,2))],np.full((20,3),np.nan)):
        _,valid,_=estimate_normals(bad);assert not valid.any()
    assert not estimate_normals(xyz[:2])[1].any()
    with pytest.raises(ValueError):NormalSettings(radius_m=-1)


def test_sign_invariance_and_masked_nan_loss():
    p=torch.tensor([[0.,0.,2.],[1.,0.,0.],[0.,0.,3.]],requires_grad=True)
    t=torch.tensor([[0.,0.,-1.],[0.,0.,1.],[float('nan')]*3]);v=torch.tensor([True,True,False])
    assert normal_loss(p,t,v).item()==.5
    normal_loss(p,t,v).backward();assert torch.isfinite(p.grad).all()
    assert normal_loss(p[:1],-t[:1],v[:1]).item()==0
    with pytest.raises(ValueError):normal_loss(p,t,torch.ones(3,dtype=torch.bool))


def test_geometry_identity_reuse_and_hash_rejection(fixture):
    f=fixture;cache=GeometryCache(f['geometry']/ROOM,f['room'],ROOM)
    ids=np.array([9,1,9,0,12]);result=cache.gather(ids)
    np.testing.assert_array_equal(result['normals'],cache.normals[ids]);assert result['normal_valid'].all()
    before=sha256(f['geometry']/ROOM/'metadata.json')
    prepare_geometry(f['room'],f['geometry']/ROOM,ROOM,[ROOM]);assert sha256(f['geometry']/ROOM/'metadata.json')==before
    with pytest.raises(ValueError):GeometryCache(f['geometry']/ROOM,f['room'],ROOM,NormalSettings(radius_m=.2))
    with pytest.raises(ValueError):cache.gather(np.array([999]))
    with pytest.raises(ValueError):prepare_geometry(f['room'],f['root']/'bad','Area_5/office_1',['Area_5/office_1'])
    xyz=np.load(f['room']/'xyz.npy');xyz[0]+=1;np.save(f['room']/'xyz.npy',xyz)
    with pytest.raises(ValueError,match='hash'):GeometryCache(f['geometry']/ROOM,f['room'],ROOM)


@pytest.mark.parametrize('dino,geometry',[(1,0),(0,1),(1,1)])
def test_losses_gradients_and_label_independence(dino,geometry):
    model=CachedDGCNNDistiller(k=4,emb_dims=32,dino_weight=dino,geometry_weight=geometry).eval()
    data=batch();data['valid_mask'][::2]=False;data['normal_valid'][1::2]=False
    data['teacher_features'][~data['valid_mask']]=torch.nan;data['normals'][~data['normal_valid']]=torch.nan
    output = model(data)
    terms = [output[name] for active, name in ((dino, 'dino_loss'), (geometry, 'geometry_loss')) if active]
    a = output['loss']
    torch.testing.assert_close(a, sum(terms))
    data['segment']=torch.full((16,),999999);b=model(data)['loss'];torch.testing.assert_close(a,b)
    a.backward();assert torch.isfinite(a)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.student.encoder.parameters())
    for module in ([model.student.projector] if dino else [])+([model.normal_head] if geometry else []):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_dino_only_exact_legacy_loss_and_rng():
    torch.manual_seed(12);a=CachedDGCNNDistiller(k=4,emb_dims=32);next_a=torch.rand(5)
    torch.manual_seed(12);b=CachedDGCNNDistiller(k=4,emb_dims=32,geometry_weight=1);next_b=torch.rand(5)
    torch.testing.assert_close(next_a,next_b)
    for key,value in a.student.state_dict().items():torch.testing.assert_close(value,b.student.state_dict()[key],rtol=0,atol=0)
    a.eval();data=batch();prediction=a.student(data['feat'].reshape(2,8,6).transpose(1,2)).transpose(1,2).reshape(16,384)
    expected=(1-torch.nn.functional.cosine_similarity(prediction,data['teacher_features'],dim=1)).mean()
    torch.testing.assert_close(a(data)['loss'],expected)


@pytest.mark.parametrize('dino,geometry,valid_dino,valid_geometry,update',[(1,1,False,False,False),(1,1,False,True,True),(1,0,False,True,False),(0,1,True,False,False)])
def test_trainer_skip_and_active_objectives(dino,geometry,valid_dino,valid_geometry,update):
    model=CachedDGCNNDistiller(k=4,emb_dims=32,dino_weight=dino,geometry_weight=geometry)
    data=batch(geometry=valid_geometry,dino=valid_dino);t=trainer(model,data)
    before=copy.deepcopy(model.state_dict());opt=copy.deepcopy(t.optimizer.state_dict());sch=copy.deepcopy(t.scheduler.state_dict())
    cpu_step(t)
    assert t.final_counters['effective_updates']==int(update)
    if not update:
        for k,v in before.items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
        assert t.optimizer.state_dict()==opt and t.scheduler.state_dict()==sch
    else:assert any(not torch.equal(v,model.state_dict()[k]) for k,v in before.items())


@pytest.mark.parametrize('condition',['scratch','dino_only','geometry_only','dino_geometry'])
def test_four_condition_integration(fixture,condition,monkeypatch):
    from ditr_dgcnn import final_hooks  # register the production selection/checkpoint hooks
    from ditr_dgcnn.final import run_tracked_training, evaluate_selected
    from ditr_dgcnn.tracking import destination
    from test_final_tracking import verify_spool
    for key, value in dict(WANDB_MODE='offline', WANDB_ENTITY='synthetic-team', WANDB_PROJECT='synthetic-study',
                           WANDB_BASE_URL='https://offline.invalid').items():
        monkeypatch.setenv(key, value)
    target = destination(offline=True)
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset

    f = fixture
    # The private test fixture uses disjoint room IDs with identical point arrays.
    test_room = 'Area_5/office_2'
    write_room(f['source'], test_room)
    manifest = json.loads(f['split'].read_text())
    manifest['test'] = [test_room]
    f['split'].write_text(json.dumps(manifest))
    dino = condition in ('dino_only', 'dino_geometry')
    geometry = condition in ('geometry_only', 'dino_geometry')
    paths = dict(source_root=str(f['source']))
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.nn.Module, 'cuda', lambda self: self)
        monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, **kwargs: self)

    def run(stage, encoder=None):
        output = f['root'] / stage
        resolved = resolve(f['study'], condition, 0, 25, 'dgcnn', stage, paths, f['split'])
        receipt = preflight(resolved, deep=True)
        assert receipt['status'] == 'PASS', receipt['errors']
        cfg = runtime_config(resolved, receipt, output, encoder=encoder, tracking=True)
        (output / 'model').mkdir(parents=True)
        cfg.dump(str(output / 'config.py'))
        sample = build_dataset(cfg.data.train)[0]
        assert sample['feat'].shape == (8, 6)
        assert ('segment' in sample) == (stage == 'supervised')
        assert ('teacher_features' in sample) == (stage == 'pretrain' and dino)
        assert ('normals' in sample) == (stage == 'pretrain' and geometry)
        assert cfg.wandb_project is None
        run_tracked_training(cfg, resolved, target, encoder)
        history, summary = verify_spool(output, resolved)
        assert 'train/loss' in history and 'effective_updates' in history
        if stage == 'pretrain':
            assert ('train/dino_loss' in history) == dino
            assert ('train/geometry_loss' in history) == geometry
            assert 'encoder_sha256' in summary
        else:
            assert 'selection/miou_13' in history and 'selected_epoch' in summary
        counts = json.loads((output / 'updates.jsonl').read_text())
        assert counts['effective_updates'] == counts['attempted_updates'] == 2
        assert (counts['valid_dino'] > 0) == (stage == 'pretrain' and dino)
        assert (counts['valid_geometry'] > 0) == (stage == 'pretrain' and geometry)
        return cfg

    encoder = None
    if condition != 'scratch':
        paths.update(teacher_index=str(f['index']) if dino else '/must-not-open',
                     geometry_root=str(f['geometry']) if geometry else '/must-not-open')
        run('pretrain')
        encoder = f['root'] / 'pretrain/model/encoder_last.pth'
        saved = torch.load(encoder, weights_only=True, map_location='cpu')
        assert set(saved) == {'encoder', 'encoder_config', 'meta', 'format'}

    paths.update(teacher_index='/must-not-open', geometry_root='/must-not-open')
    cfg = run('supervised', encoder)
    output = Path(cfg.save_path)
    transfer = output / 'encoder_transfer.json'
    if encoder:
        receipt = json.loads(transfer.read_text())
        assert receipt['checkpoint_sha256'] == sha256(encoder)
        assert receipt['encoder_tensors_and_buffers_equal'] and receipt['head_unchanged']
    else:
        assert not transfer.exists()
    selected = torch.load(output / 'model/model_best.pth', weights_only=True, map_location='cpu')
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model)
    fresh_head = copy.deepcopy(dict(model.student.classifier.named_parameters()))
    model.load_state_dict(selected['state_dict'], strict=True)
    assert any(not torch.equal(p, fresh_head[k]) for k, p in model.student.classifier.named_parameters())
    result = evaluate(model.cuda(), build_dataset(cfg.data.test))
    assert result['evaluated_points'] == 49 and result['rooms'][0]['coverage'] == 1
    assert result['miou_13'] == selected['best_metric_value']


    resolved = resolve(f['study'], condition, 0, 25, 'dgcnn', 'evaluate', paths, f['split'])
    args = SimpleNamespace(checkpoint=output/'model/model_best.pth', diagnostic=False, output=output/'report')
    reported = evaluate_selected(resolved, preflight(resolved), args, target, 'cpu')
    assert reported['miou_13'] == result['miou_13']
    history, summary = verify_spool(args.output, resolved)
    assert 'iou/wall' in history and 'miou_13' in summary
    tracking = json.loads((args.output/'tracking.json').read_text())
    parent = json.loads((output/'tracking.json').read_text())
    assert tracking['summary']['supervised_run_id'] == parent['run_id'] != tracking['run_id']
    assert tracking['summary']['role'] == 'area5_benchmark_after_selection'


def test_missing_caches_never_shrink_and_no_teacher_for_geometry(fixture):
    f=fixture;paths=dict(source_root=str(f['source']),geometry_root=str(f['geometry']),teacher_index='/missing')
    cfg=resolve(f['study'],'dino_geometry',0,25,'dgcnn','pretrain',paths,f['split'])
    assert preflight(cfg)['status']=='BLOCKED'
    cfg['dino_weight']=0;assert preflight(cfg)['status']=='PASS'
    meta=f['geometry']/ROOM/'metadata.json';value=json.loads(meta.read_text());value['valid_points']=0;meta.write_text(json.dumps(value))
    assert preflight(cfg)['status']=='BLOCKED'


def test_full_room_metrics_ignore_absent_coverage(fixture):
    m=metrics(confusion_matrix(np.array([0,0,1,-1]),np.array([0,1,1,12])))
    assert m['evaluated_points']==3 and m['per_class']['ceiling']['fn']==1
    assert m['per_class']['sofa']['absent_support'] and m['per_class']['sofa']['iou']==0
    dataset=S3DISRoomFragments(str(fixture['source']),['Area_5/office_1'],str(fixture['split']),max_points=8)
    sample=dataset[0];sample['fragment_list'][0]['point_ids'][0]=sample['fragment_list'][1]['point_ids'][0]
    with pytest.raises(ValueError):infer_room(CachedDGCNNSegmentor(k=4,emb_dims=32),sample)


def test_safe_cli_and_plan(tmp_path,monkeypatch,fixture):
    args = ['preflight', '--condition', 'scratch', '--stage', 'supervised']
    before=set(tmp_path.iterdir())
    with patch('ditr_dgcnn.final.initialize_runtime',side_effect=AssertionError('runtime must not load')):
        monkeypatch.delenv("S3DIS_SPLIT", raising=False)
        missing = main(args)
        assert missing['status'] == 'BLOCKED' and 'S3DIS_SPLIT' in missing['errors'][0]
        absent = main(args + ['--split-manifest', str(tmp_path / 'absent.json')])
        assert absent['status'] == 'BLOCKED' and 'absent.json' in absent['errors'][0]
        monkeypatch.setenv("S3DIS_SPLIT",str(fixture["split"]))
        private = main(args + ['--source-root', str(fixture['source'])])
        assert private['status'] == 'BLOCKED' and 'common area-holdout manifest' in private['errors'][0]
        main(['pretrain','--dry-run'])
        with pytest.raises(SystemExit):main(['pretrain'])
        with pytest.raises(SystemExit):main(['evaluate','--execute'])
    jobs=plan(load_study());assert len({j['id'] for j in jobs})==len(jobs)
    pre=[j for j in jobs if j['stage']=='pretrain' and not j['optional']];assert len(pre)==9
    assert len([j for j in jobs if j['stage']=='supervised' and not j['optional']])==24
    assert set(tmp_path.iterdir())==before


def test_encoder_contract_rejects_other_method():
    c=dict(protocol='x',split_train='a',pretrain_rooms='b',benchmark='c',condition='dino_only',backbone='dgcnn',seed=0,inputs='XYZRGB',study_sha256='d',stage='pretrain')
    validate_encoder_contract(c,dict(c,stage='supervised',labeled_rooms='new'))
    with pytest.raises(ValueError):validate_encoder_contract(c,dict(c,condition='dino_geometry'))


def test_full_checkpoint_resume_and_incompatible_contract(fixture):
    from ditr_dgcnn.final_hooks import FinalCheckpointSaver,FinalCheckpointLoader
    f=fixture;model=CachedDGCNNDistiller(k=4,emb_dims=32);data=batch();t=trainer(model,data);cpu_step(t)
    output=f['root']/'resume';(output/'model').mkdir(parents=True)
    t.cfg=SimpleNamespace(save_path=str(output),evaluate=False,enable_amp=False,resume=False,
                          final_contract={'protocol':'synthetic','seed':0})
    t.epoch=0;t.best_metric_value=-float('inf');t.logger=SimpleNamespace(info=lambda *a:None)
    saver=FinalCheckpointSaver();saver.trainer=t;saver.after_epoch()
    saved=copy.deepcopy(t.model.state_dict());expected_opt=copy.deepcopy(t.optimizer.state_dict())
    restored=trainer(CachedDGCNNDistiller(k=4,emb_dims=32),batch());restored.logger=t.logger
    restored.cfg=SimpleNamespace(resume=True,weight=str(output/'model/model_last.pth'),final_contract=t.cfg.final_contract,enable_amp=False)
    loader=FinalCheckpointLoader(strict=True);loader.trainer=restored
    with patch.object(torch.UntypedStorage,'cuda',lambda self,*a,**kw:self):loader.before_train()
    assert restored.start_epoch==1 and restored.final_counters==t.final_counters
    assert restored.scheduler.state_dict()==t.scheduler.state_dict()
    for k,v in saved.items():torch.testing.assert_close(v,restored.model.state_dict()[k],rtol=0,atol=0)
    assert restored.optimizer.state_dict()['param_groups']==expected_opt['param_groups']
    for key,record in expected_opt['state'].items():
        for field,value in record.items():torch.testing.assert_close(value,restored.optimizer.state_dict()['state'][key][field])
    restored.cfg.final_contract={'protocol':'different'}
    with pytest.raises(ValueError,match='resume contract'):loader.before_train()


def test_diagnostics_fixed_selection_and_contract(fixture):
    f=fixture;split=load_split(f['split']);xyz=np.load(f['room']/'xyz.npy')
    np.testing.assert_array_equal(display_ids(xyz),display_ids(xyz))
    paths=dict(source_root=str(f['source']),geometry_root=str(f['geometry']),teacher_index=str(f['index']))
    files=[]
    from ditr_dgcnn.final_config import digest
    for condition in ('scratch','dino_only','geometry_only','dino_geometry'):
        cfg=resolve(f['study'],condition,0,25,'dgcnn','supervised',paths,f['split'])
        identity=contract(cfg,preflight(cfg))
        meta=dict(room_id=ROOM,class_names=CLASS_NAMES,source_xyz_sha256=sha256(f['room']/'xyz.npy'),
                  source_labels_sha256=sha256(f['room']/'labels.npy'),contract=identity)
        path=f['root']/(condition+'-prediction.npz')
        # Explicitly synthetic fixtures, identical across methods: no simulated improvement.
        np.savez(path,prediction=np.zeros(49,dtype=np.int64),point_ids=np.arange(49),metadata=json.dumps(meta))
        files.append(condition+'='+str(path))
    result=visualize(cfg,files,f['root']/'visual')
    assert result['membership']==dict(eligible_train=True,pretrain=True,labeled=True)
    assert result['scores']['scratch']['evaluated_points']==49
    assert all(v['iou']==0 for v in result['signed_joint_minus_baseline']['scratch'].values())
    with pytest.raises(FileExistsError):visualize(cfg,files,f['root']/'visual')
    path=Path(files[0].split('=',1)[1]);meta['room_id']='Area_1/office_11'
    np.savez(path,prediction=np.zeros(49,dtype=np.int64),point_ids=np.arange(49),metadata=json.dumps(meta))
    with pytest.raises(ValueError,match='Incompatible'):load_predictions(files,f['room'],split)


def test_deterministic_epoch_sampling_and_supervision_labels(fixture):
    f=fixture
    dataset=CachedS3DISBlocks(str(f['source']),[ROOM],str(f['split']),phase='distill',use_teacher=False,
         geometry_root=str(f['geometry']),npoints=8,samples_per_epoch=2,deterministic_epoch=True,drop_pretrain_labels=True)
    dataset.set_epoch(2);a=dataset[0];dataset.set_epoch(3);b=dataset[0];dataset.set_epoch(2);c=dataset[0]
    torch.testing.assert_close(a['point_ids'],c['point_ids']);assert not torch.equal(a['point_ids'],b['point_ids'])
    assert 'segment' not in a and 'teacher_features' not in a
    # Change labels only in the already verified loaded source object.
    dataset._loaded[ROOM].labels=np.full(49,12,dtype=np.int64)
    d=dataset[0]
    for key in ('feat','point_ids','normals','normal_valid'):torch.testing.assert_close(a[key],d[key])


def test_ptv3_actual_dependency_status():
    import importlib.util
    if importlib.util.find_spec('spconv') is None:
        pytest.skip('Real PTv3 dependency unavailable: spconv; no mock certification')
    # A prepared GPU environment should run the real adapter and check duplicate mapping.
    if not torch.cuda.is_available():pytest.skip('PTv3 requires GPU for its sparse implementation')
    from ditr_dgcnn.ptv3 import PTv3Encoder
    model=PTv3Encoder().cuda().eval();x=torch.rand(2,6,64,device='cuda');x[:,:,1]=x[:,:,0]
    with torch.inference_mode():features=model(x)
    assert features.shape==(2,256,64);torch.testing.assert_close(features[:,:,0],features[:,:,1])



def test_full_room_selection_hook_keeps_bn_frozen_and_first_tie(fixture):
    from ditr_dgcnn.final_hooks import FullRoomEvaluator,FinalCheckpointSaver
    f=fixture;paths=dict(source_root=str(f['source']),geometry_root=str(f['geometry']),teacher_index=str(f['index']))
    r=resolve(f['study'],'scratch',0,25,'dgcnn','supervised',paths,f['split'])
    cfg=runtime_config(r,preflight(r),f['root']/'selection')
    output=Path(cfg.save_path);(output/'model').mkdir(parents=True)
    model=CachedDGCNNSegmentor(k=4,emb_dims=32)
    t=trainer(model,batch());t.cfg=cfg;t.epoch=0;t.best_metric_value=-float('inf');t.logger=SimpleNamespace(info=lambda *a:None)
    before=copy.deepcopy(model.state_dict())
    hook=FullRoomEvaluator();hook.trainer=t;hook.after_epoch()
    for k,v in before.items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
    saver=FinalCheckpointSaver();saver.trainer=t;saver.after_epoch()
    assert torch.load(output/'model/model_best.pth',weights_only=True)['epoch']==1
    t.epoch=1;hook.after_epoch();saver.after_epoch()
    assert torch.load(output/'model/model_last.pth',weights_only=True)['epoch']==2
    assert torch.load(output/'model/model_best.pth',weights_only=True)['epoch']==1
    assert len((output/'legacy_validation.jsonl').read_text().splitlines())==2


def test_real_execution_rejects_alternate_test_stack():
    from ditr_dgcnn.final import initialize_runtime
    import sys
    if sys.version_info[:2]!=(3,11) or torch.__version__.split('+')[0]!='2.4.1':
        with pytest.raises(RuntimeError,match='prepared Python'):
            initialize_runtime()


def test_benchmark_uses_selection_fragment_settings(fixture, monkeypatch):
    from ditr_dgcnn.final import evaluate_selected
    from contextlib import nullcontext
    from unittest.mock import Mock
    f = fixture
    f['study']['block_size'] = 0.75
    resolved = resolve(f['study'], 'scratch', 0, 25, 'dgcnn', 'supervised',
                       dict(source_root=str(f['source'])), f['split'])
    receipt = preflight(resolved)
    selection = runtime_config(resolved, receipt, f['root']/'selection')
    model = CachedDGCNNSegmentor(k=4, emb_dims=32)
    checkpoint = f['root']/'selected.pth'
    torch.save(dict(final_contract=contract(resolved, receipt), state_dict=model.state_dict(), epoch=1, tracking_run_id='run'), checkpoint)
    captured = {}
    def dataset(**kwargs):
        captured.update(kwargs)
        return object()
    monkeypatch.setattr('ditr_dgcnn.final.initialize_runtime', lambda: None)
    monkeypatch.setattr('ditr_dgcnn.data.S3DISRoomFragments', dataset)
    monkeypatch.setattr('ditr_dgcnn.evaluation.evaluate', lambda *args, **kw: dict(miou_13=0., overall_accuracy=0., evaluated_points=1, per_class={}))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.nn.Module, 'cuda', lambda self: self)
    monkeypatch.setattr('ditr_dgcnn.final.completed_artifact', lambda *a: dict(run_id='run',summary=dict(selected_epoch=1,selected_miou_13=0.,selected_checkpoint_sha256=sha256(checkpoint))))
    monkeypatch.setattr('ditr_dgcnn.final.tracked_phase', lambda *a: nullcontext((Mock(), {})))
    evaluate_selected(resolved, receipt, SimpleNamespace(checkpoint=checkpoint, diagnostic=False, output=f['root']/'eval'), {}, 'cpu')
    assert captured.get('block_size', 1.5) == selection.data.test.block_size
    assert captured.get('seed', 0) == selection.data.test.seed
    assert captured['max_points'] == selection.data.test.max_points


def test_encoder_contract_rejects_changed_overlapping_source():
    source = dict(protocol='x', split_train='a', pretrain_rooms='b', benchmark='c',
                  condition='dino_only', backbone='dgcnn', seed=0, inputs='XYZRGB',
                  study_sha256='d', stage='pretrain',
                  cache_identities={'sources': {'Area_1/office_1': 'original',
                                                'Area_2/office_1': 'unlabeled'}})
    target = dict(source, stage='supervised', cache_identities={'sources': {
        'Area_1/office_1': 'original', 'Area_5/office_1': 'validation'}})
    validate_encoder_contract(source, target)
    target['cache_identities']['sources']['Area_1/office_1'] = 'changed'
    with pytest.raises(ValueError, match='source.*Area_1/office_1'):
        validate_encoder_contract(source, target)


def test_common_encoder_reused_across_label_budgets():
    marker = dict(name='s3dis-area-holdout', version=2, test_area=5,
                  teacher_policy={'model':'dinov2_vits14'}, label_budget=dict(percent=25,seed=0))
    source = dict(protocol=marker, split_train='a', pretrain_rooms='b', benchmark='c',
                  condition='dino_only', backbone='dgcnn', seed=0, inputs='XYZRGB',
                  study_sha256='d', stage='pretrain')
    target = copy.deepcopy(source)
    target.update(stage='supervised', labeled_rooms='different')
    target['protocol']['label_budget']['percent'] = 100
    validate_encoder_contract(source,target)
    target['protocol']['teacher_policy']['model'] = 'changed'
    with pytest.raises(ValueError,match='protocol'):
        validate_encoder_contract(source,target)


@pytest.mark.parametrize('operation,condition,extra', [
    ('pretrain', 'dino_only', []),
    ('prepare-geometry', 'geometry_only', []),
    ('supervised', 'scratch', []),
    ('evaluate', 'scratch', ['--confirm-benchmark']),
])
def test_final_execution_refuses_private_split(fixture,monkeypatch,operation,condition,extra):
    f=fixture
    monkeypatch.setattr('ditr_dgcnn.final.initialize_runtime',lambda: pytest.fail('runtime must not load'))
    with pytest.raises(ValueError,match='common area-holdout manifest'):
        main([operation,'--execute','--condition',condition,'--labels','25',
              '--source-root',str(f['source']),'--split-manifest',str(f['split']),
              '--teacher-index',str(f['index']),
              '--study',str(f['study_path']),'--output',str(f['root']/'not-created')] + extra)
    assert not (f['root']/'not-created').exists()
