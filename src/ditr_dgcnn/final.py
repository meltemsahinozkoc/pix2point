"""Explicitly gated final-study launcher. Planning never loads a model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from .final_config import ROOT,load_study,plan,resolve,preflight,contract,digest,source_path


def runtime_config(resolved, receipt, save_path, encoder=None, resume=None):
    from pointcept.utils.config import Config
    from .runtime import DITR_REVISION
    cfg=Config.fromfile(str(ROOT/'configs/cached_dgcnn/runtime.py'))
    r=resolved; s=r['study']; split=r['split']; pre=r['stage']=='pretrain'
    cfg.save_path=str(Path(save_path).resolve()); cfg.seed=r['seed']
    cfg.epoch=cfg.eval_epoch=s['pretrain_epochs'] if pre else s['supervised_epochs']
    cfg.batch_size=s['batch_size'];cfg.batch_size_val=1;cfg.batch_size_test=1
    cfg.num_worker=1  # upstream default_setup multiplies model seed by workers
    cfg.full_room_validation=not pre;cfg.evaluate=not pre;cfg.weight=resume;cfg.resume=bool(resume)
    cfg.final_contract=contract(r,receipt)
    cfg.final_contract['official_revision']=DITR_REVISION
    cfg.final_contract['implementation_sha']=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    cfg.model=dict(type='CachedDGCNNDistiller' if pre else 'CachedDGCNNSegmentor',
                   k=s['k'],emb_dims=s['emb_dims'],backbone=r['backbone'])
    if pre: cfg.model.update(dino_weight=r['dino_weight'],geometry_weight=r['geometry_weight'])
    train=dict(type='CachedS3DISBlocks',room_cache_root=r['paths']['source_root'],split_path=r['split_path'],
               rooms=split['distill_train'] if pre else split.get('labeled_train',split['train_pool']),
               phase='distill' if pre else 'finetune',npoints=s['npoints'],samples_per_epoch=s['samples_per_epoch'],
               seed=r['seed'],block_size=s['block_size'],voxel_size=s['voxel_size'],loop=1,deterministic_epoch=True,
               drop_pretrain_labels=True)
    if pre:
        train.update(use_teacher=bool(r['dino_weight']),teacher_index=r['paths'].get('teacher_index') if r['dino_weight'] else None,
                     geometry_root=r['paths'].get('geometry_root') if r['geometry_weight'] else None,normal_settings=s['normal_settings'])
    test=dict(type='S3DISRoomFragments',room_cache_root=r['paths']['source_root'],split_path=r['split_path'],
              rooms=split['val'],split='val',max_points=2048,block_size=s['block_size'],seed=0)
    from .splits import CLASS_NAMES
    cfg.data=dict(num_classes=13,ignore_index=-1,names=CLASS_NAMES,train=train,test=test)
    cfg.hooks=[dict(type='FinalCheckpointLoader',strict=True)]
    if not pre and r['condition']!='scratch' and not resume:
        if not encoder: raise ValueError('Fine-tuning requires --encoder')
        cfg.hooks.append(dict(type='CachedEncoderLoader',path=str(encoder)))
    cfg.hooks += [dict(type='IterationTimer',warmup_iter=2),dict(type='InformationWriter')]
    if not pre: cfg.hooks.append(dict(type='FullRoomEvaluator'))
    cfg.hooks.append(dict(type='FinalCheckpointSaver'))
    if pre: cfg.hooks.append(dict(type='CachedEncoderSaver',filename='encoder_last.pth'))
    return cfg


def initialize_runtime():
    import sys
    import torch
    if sys.version_info[:2] != (3,11) or torch.__version__.split('+')[0] != '2.4.1':
        raise RuntimeError('Real execution requires the prepared Python 3.11 / torch 2.4.1 runtime; alternate versions are for synthetic tests only')
    from .runtime import bootstrap
    from .upstream import minimal_runtime
    minimal_runtime(bootstrap(os.environ.get('DITR_ROOT')))
    from . import register
    register()
    from . import final_hooks


def train(resolved,receipt,args):
    initialize_runtime()
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Real training requires a visible CUDA device; CPU synthetic tests are separate')
    cfg=runtime_config(resolved,receipt,args.output,args.encoder,args.resume)
    from .runtime import validate_run_paths,validate_runtime_config,_worker
    validate_runtime_config(cfg);validate_run_paths('train',cfg)
    output=Path(cfg.save_path)
    if args.resume:
        old=json.loads((output/'run_manifest.json').read_text())
        if old['contract']!=dict(cfg.final_contract): raise ValueError('Resume contract differs from run manifest')
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output/'model').mkdir()
        cfg.dump(str(output/'config.py'))
        code=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        manifest=dict(code_sha=code,contract=dict(cfg.final_contract),resolved_config=resolved,
                      resolved_config_sha256=digest(resolved),runtime_config=cfg._cfg_dict.to_dict(),
                      runtime_config_sha256=digest(cfg._cfg_dict.to_dict()),scheduled_updates=cfg.epoch*(resolved['study']['samples_per_epoch']//cfg.batch_size),
                      environment=dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0)))
        (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    _worker(cfg,'train')


def evaluate_command(resolved,receipt,args):
    initialize_runtime()
    import torch
    from pointcept.models import build_model
    from .data import S3DISRoomFragments
    from .evaluation import evaluate
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    checkpoint_contract=state.get('final_contract',{})
    # Validate scientific identity against the selected supervised job, not eval-stage cache identity.
    expected=contract(dict(resolved,stage='supervised'),receipt)
    for key in ('protocol','split_train','pretrain_rooms','benchmark','labeled_rooms','condition','backbone','seed','study_sha256'):
        if checkpoint_contract.get(key)!=expected[key]: raise ValueError(f'Checkpoint/evaluation mismatch: {key}')
    saved_sources=checkpoint_contract.get('cache_identities',{}).get('sources',{})
    for room,identity in receipt['identities']['sources'].items():
        if saved_sources.get(room)!=identity: raise ValueError(f'Checkpoint/evaluation source mismatch: {room}')
    model=build_model(dict(type='CachedDGCNNSegmentor',k=resolved['study']['k'],emb_dims=resolved['study']['emb_dims'],backbone=resolved['backbone']))
    model.load_state_dict(state['state_dict'],strict=True)
    if not torch.cuda.is_available(): raise RuntimeError('Real evaluation requires the prepared GPU runtime')
    model.cuda().eval()
    split=resolved['split']
    dataset=S3DISRoomFragments(room_cache_root=resolved['paths']['source_root'],rooms=['Area_1/office_10'] if args.diagnostic else split['test'],
                              split_path=resolved['split_path'],split='diagnostic' if args.diagnostic else 'test',max_points=2048,
                              block_size=resolved['study']['block_size'],seed=0)
    from .cache import sha256
    identity=dict(checkpoint_contract,checkpoint_sha256=sha256(args.checkpoint))
    return evaluate(model,dataset,args.output,identity,'training_room_diagnostic' if args.diagnostic else 'area5_benchmark_after_selection')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['plan','preflight','prepare-geometry','pretrain','supervised','evaluate','visualize','profile'])
    parser.add_argument('--condition',choices=['scratch','dino_only','geometry_only','dino_geometry'],default='dino_geometry')
    parser.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--labels',type=int,choices=[25,100],default=25)
    parser.add_argument('--backbone',choices=['dgcnn','ptv3'],default='dgcnn')
    parser.add_argument('--study');parser.add_argument('--split-manifest')
    parser.add_argument('--stage',choices=['pretrain','supervised','evaluate','prepare-geometry'],default='pretrain')
    parser.add_argument('--source-root',default=os.environ.get('S3DIS_CACHE_ROOT'))
    parser.add_argument('--geometry-root',default=os.environ.get('GEOMETRY_ROOT'))
    parser.add_argument('--teacher-index',default=os.environ.get('ALIGNED_INDEX'))
    parser.add_argument('--output');parser.add_argument('--encoder');parser.add_argument('--checkpoint');parser.add_argument('--resume')
    parser.add_argument('--execute',action='store_true');parser.add_argument('--confirm-benchmark',action='store_true')
    parser.add_argument('--diagnostic',action='store_true')
    parser.add_argument('--deep',action='store_true');parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--predictions',nargs='*',default=[])
    args=parser.parse_args(argv);study=load_study(args.study)
    if args.operation=='plan':
        result=plan(study);print(json.dumps(result,indent=2));return result
    if not args.dry_run:
        if args.operation!='preflight' and not args.execute:
            parser.error('Execution requires --execute; use plan, preflight or --dry-run for inspection')
        if args.operation=='evaluate' and not args.confirm_benchmark and not args.diagnostic:
            parser.error('Final Area-5 benchmark requires --confirm-benchmark; this is the same Area used for selection')
    stage=args.stage if args.operation=='preflight' else args.operation
    common_stage = stage in ('pretrain', 'supervised', 'evaluate')
    if stage in ('visualize','profile'): stage='supervised'
    try:
        paths = dict(source_root=args.source_root, geometry_root=args.geometry_root, teacher_index=args.teacher_index)
        cfg = resolve(study, args.condition, args.seed, args.labels, args.backbone, stage, paths, args.split_manifest)
        if common_stage and not args.dry_run and not isinstance(cfg['split'].get('protocol'), dict):
            raise ValueError('Final experiments require the common area-holdout manifest from ditr_dgcnn.protocol')
    except (ValueError, OSError) as error:
        if args.operation != 'preflight':
            raise
        result = dict(status='BLOCKED', stage=stage, errors=[str(error)])
        print(json.dumps(result, indent=2))
        return result
    if args.dry_run:
        print(json.dumps(cfg,indent=2));return cfg
    if args.operation=='profile':
        if not args.output: parser.error('--output is required')
        from .profiling import profile
        return profile(cfg,args.output)
    receipt=preflight(cfg,args.deep)
    if args.operation=='preflight':
        print(json.dumps(receipt,indent=2));return receipt
    if receipt['errors']: raise ValueError(json.dumps(receipt,indent=2))
    if args.operation=='prepare-geometry':
        if not args.geometry_root: parser.error('--geometry-root is required')
        from .geometry import prepare_geometry,NormalSettings
        for room in cfg['split']['distill_train']:
            prepare_geometry(source_path(args.source_root,room),Path(args.geometry_root)/room,room,
                             cfg['split']['distill_train'],NormalSettings(**study['normal_settings']))
        return
    if not args.output: parser.error('--output is required')
    if args.operation in ('pretrain','supervised'): return train(cfg,receipt,args)
    if args.operation=='evaluate':
        if not args.checkpoint: parser.error('--checkpoint is required')
        return evaluate_command(cfg,receipt,args)
    if args.operation=='visualize':
        from .diagnostics import visualize
        return visualize(cfg,args.predictions,args.output)


if __name__=='__main__':
    result=main()
    if isinstance(result,dict) and result.get('status')=='BLOCKED':
        raise SystemExit(2)
