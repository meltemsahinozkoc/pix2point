"""Pure configuration, dependency plans and bounded metadata-only preflight."""
import hashlib
import json
import os
from pathlib import Path
from .splits import load_split, room_hash

ROOT = Path(__file__).resolve().parents[2]
BASE_MAIN_SHA = 'cee1c418f4f95f1f732a34672bc523b076cc9686'
CONDITIONS = {'scratch':(0.,0.),'dino_only':(1.,0.),'geometry_only':(0.,1.),'dino_geometry':(1.,1.)}
TEACHER_POLICY = dict(model_repo='facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8',
    model_name='dinov2_vits14',image_size=518,patch_size=14,feature_dim=384,depth_scale=512,
    depth_tolerance_m=.2,aggregation='average valid view features, then L2 normalize',storage_dtype='float16')

TEACHER_METADATA = dict(model=TEACHER_POLICY['model_name'],repository=TEACHER_POLICY['model_repo'],
    requires_grad=False,eval_mode=True,patch_size=14,feature_dim=384,input_size=[518,518],
    normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225]),
    image_transform='PIL RGB, bicubic square resize, no crop/pad/augmentation',
    pixel_to_feature='2*(uv+0.5)/original_WH-1; bilinear grid_sample; align_corners=False; border')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_study(path=None):
    return json.loads(Path(path or ROOT/'configs/final/study.json').read_text())


def split_path(budget):
    if budget not in (25,100):
        raise ValueError('Only 25% and 100% budgets are declared')
    return ROOT/f'configs/final/area5_labels{budget}.json'


def plan(study):
    jobs = [dict(id='source-rooms',stage='prepare_sources',external='shared aligned-data tools'),
            dict(id='teacher-targets',stage='prepare_teacher',depends=['source-rooms'],external='shared aligned-data tools'),
            dict(id='geometry-targets',stage='prepare_geometry',depends=['source-rooms'])]
    for backbone,conditions in [('dgcnn',study['conditions']),('ptv3',study['optional_ptv3_conditions'])]:
        for condition in conditions:
            for seed in study['seeds']:
                pretrain = f'{backbone}/{condition}/seed{seed}/pretrain'
                if condition != 'scratch':
                    targets = ['teacher-targets'] if condition=='dino_only' else ['geometry-targets'] if condition=='geometry_only' else ['teacher-targets','geometry-targets']
                    jobs.append(dict(id=pretrain,stage='pretrain',depends=['source-rooms']+targets,optional=backbone=='ptv3'))
                for budget in study['label_budgets']:
                    run = f'{backbone}/{condition}/seed{seed}/labels{budget}'
                    jobs.extend([dict(id=run,stage='supervised',depends=['source-rooms'] if condition=='scratch' else [pretrain],optional=backbone=='ptv3'),
                                 dict(id=run+'/area5_benchmark',stage='evaluate',depends=[run],optional=backbone=='ptv3'),
                                 dict(id=run+'/diagnostic-predictions',stage='evaluate_diagnostic',depends=[run],optional=backbone=='ptv3')])
    for seed in study['seeds']:
        for budget in study['label_budgets']:
            jobs.append(dict(id=f'dgcnn/comparison/seed{seed}/labels{budget}',stage='visualize',optional=False,
                             depends=[f'dgcnn/{c}/seed{seed}/labels{budget}/diagnostic-predictions' for c in study['conditions']]))
    return jobs


def resolve(study, condition, seed, budget, backbone, stage, paths, manifest=None):
    if condition not in CONDITIONS or seed not in study['seeds'] or backbone not in ('dgcnn','ptv3'):
        raise ValueError('Undeclared condition, seed or backbone')
    if backbone=='ptv3' and condition not in study['optional_ptv3_conditions']:
        raise ValueError('Only the declared PTv3 pair is configured')
    manifest = Path(manifest or split_path(budget)).resolve()
    split = load_split(manifest,require_class_names=True)
    dino,geometry = CONDITIONS[condition]
    dino *= study['dino_weight']; geometry *= study['geometry_weight']
    if (condition in ('dino_only','dino_geometry') and dino<=0) or (condition in ('geometry_only','dino_geometry') and geometry<=0):
        raise ValueError('Requested objective must have positive weight')
    if stage=='pretrain' and condition=='scratch':
        raise ValueError('Scratch has no pretraining stage')
    return dict(study=study,condition=condition,seed=seed,budget=budget,backbone=backbone,stage=stage,
                split_path=str(manifest),split=split,paths=paths,dino_weight=dino,geometry_weight=geometry)


def source_path(root,room):
    root = Path(root)
    nested = root/'rooms'/room
    return nested if (nested/'metadata.json').is_file() else root/room


def preflight(resolved, deep=False):
    """No imports of torch, model, teacher or runtime; default reads JSON only."""
    cfg=resolved; split=cfg['split']; paths=cfg['paths']; stage=cfg['stage']
    rooms = split['distill_train'] if stage in ('pretrain','prepare-geometry') else sorted(set(split.get('labeled_train',split['train_pool'])) | set(split['val'])) if stage=='supervised' else split['val']
    errors=[]; sources={}; teachers={}; geometry={}
    teacher_records={}
    if stage=='pretrain' and cfg['dino_weight']:
        index=paths.get('teacher_index')
        if not index or not Path(index).is_file():
            errors.append('Missing teacher index')
        else:
            records=json.loads(Path(index).read_text()).get('rooms',[])
            if len({r['room_id'] for r in records}) != len(records):
                errors.append('Duplicate teacher index rooms')
            teacher_records={r['room_id']:r for r in records}
    for room in rooms:
        root=source_path(paths.get('source_root') or '/nonexistent',room)
        meta_path=root/'metadata.json'
        if not meta_path.is_file():
            errors.append(f'Missing source metadata: {room}'); continue
        meta=json.loads(meta_path.read_text()); sources[room]=digest(meta)
        if meta.get('source',{}).get('room_id')!=room or not isinstance(meta.get('num_points'),int) or meta['num_points']<=0:
            errors.append(f'Invalid source identity/count: {room}')
        for name in ('xyz.npy','rgb.npy','labels.npy','instance.npy'):
            if not (root/name).is_file(): errors.append(f'Missing source {name}: {room}')
        if deep:
            from .cache import sha256
            for name,expected in meta['cache_sha256'].items():
                if name not in ('xyz.npy','rgb.npy','labels.npy','instance.npy'): raise ValueError('Unexpected source artifact name')
                if sha256(root/name)!=expected: errors.append(f'Source hash mismatch: {room}/{name}')
        if stage=='pretrain' and cfg['dino_weight']:
            record=teacher_records.get(room,{})
            teacher=Path(record.get('root','/nonexistent'))
            if not teacher.is_absolute(): teacher=Path(paths['teacher_index']).parent/teacher
            if record.get('status')!='VERIFIED' or not (teacher/'metadata.json').is_file() or not (teacher/'verification.json').is_file():
                errors.append(f'Missing verified teacher: {room}'); continue
            from .cache import sha256
            tm=json.loads((teacher/'metadata.json').read_text()); verification=json.loads((teacher/'verification.json').read_text())
            teachers[room]=sha256(teacher/'metadata.json')
            if verification.get('status')!='PASS' or verification.get('metadata_sha256')!=teachers[room] or record.get('metadata_sha256')!=teachers[room] or record.get('verification_sha256')!=sha256(teacher/'verification.json'):
                errors.append(f'Teacher verification mismatch: {room}')
            if tm.get('room_id')!=room or tm.get('valid_points',0)<1 or tm.get('source_room_sha256')!=meta.get('cache_sha256'):
                errors.append(f'Teacher source/validity mismatch: {room}')
            if any(tm.get('config',{}).get(k)!=v for k,v in TEACHER_POLICY.items()):
                errors.append(f'Teacher policy mismatch: {room}')
            if any(tm.get('teacher',{}).get(k)!=v for k,v in TEACHER_METADATA.items()):
                errors.append(f'Teacher preprocessing/frozen-state mismatch: {room}')
            if not isinstance(tm.get('teacher',{}).get('checkpoint_sha256'),str) or len(tm['teacher']['checkpoint_sha256'])!=64:
                errors.append(f'Missing teacher checkpoint identity: {room}')
            if not (teacher/'views.json').is_file() or tm.get('views_sha256')!=sha256(teacher/'views.json'):
                errors.append(f'Teacher eligible-view inventory mismatch: {room}')
            for name in ('teacher_features.npy','valid_mask.npy','point_ids.npy','view_counts.npy'):
                if not (teacher/name).is_file(): errors.append(f'Missing teacher {name}: {room}')
            if deep:
                from .cache import AlignedTeacherCache
                AlignedTeacherCache(teacher,root).validate_artifacts()
        if stage=='pretrain' and cfg['geometry_weight']:
            normal=Path(paths.get('geometry_root') or '/nonexistent')/room
            if not (normal/'metadata.json').is_file():
                errors.append(f'Missing geometry: {room}'); continue
            gm=json.loads((normal/'metadata.json').read_text());geometry[room]=digest(gm)
            if gm.get('room_id')!=room or gm.get('source_xyz_sha256')!=meta.get('cache_sha256',{}).get('xyz.npy') or gm.get('settings')!=cfg['study']['normal_settings'] or gm.get('valid_points',0)<1:
                errors.append(f'Geometry identity/settings/validity mismatch: {room}')
            for name in ('normals.npy','valid.npy','reason.npy','point_ids.npy'):
                if not (normal/name).is_file(): errors.append(f'Missing geometry {name}: {room}')
            if deep:
                from .geometry import GeometryCache,NormalSettings
                GeometryCache(normal,root,room,NormalSettings(**cfg['study']['normal_settings']))
    import importlib.util
    dependencies={name:importlib.util.find_spec(name) is not None for name in ('torch','scipy','spconv','torch_scatter','timm')}
    return dict(dependencies=dependencies, runtime_verification='metadata only; no GPU or model probe',status='BLOCKED' if errors else 'PASS',depth='deep' if deep else 'metadata only',errors=errors,
                requested_rooms=len(rooms),source_rooms=len(sources),teacher_rooms=len(teachers),geometry_rooms=len(geometry),
                identities=dict(sources=sources,teachers=teachers,geometry=geometry))


def contract(cfg, receipt):
    split=cfg['split']; study=cfg['study']
    identity=dict(protocol=split.get('protocol','legacy_strict'),protocol_version=split.get('protocol_version',1),split_train=room_hash(split['train_pool']),
                  pretrain_rooms=room_hash(split['distill_train']),benchmark=room_hash(split['val']),
                  labeled_rooms=room_hash(split.get('labeled_train',split['train_pool'])),
                  stage=cfg['stage'],condition=cfg['condition'],backbone=cfg['backbone'],seed=cfg['seed'],
                  inputs='XYZRGB',study_sha256=digest(study),cache_identities=receipt['identities'],base_main_sha=BASE_MAIN_SHA)
    if cfg['stage']=='pretrain': identity.pop('labeled_rooms')
    return identity
