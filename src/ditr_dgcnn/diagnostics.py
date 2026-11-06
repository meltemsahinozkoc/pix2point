"""Fixed training-room case study. Metrics use all points; plots use fixed IDs."""
import json
from pathlib import Path
import numpy as np
from .cache import sha256
from .evaluation import confusion_matrix,metrics
from .final_config import source_path

ROOM = 'Area_1/office_10'
# Same class-ordered colors as the preserved midterm report script.
PALETTE=np.array([[230,230,230],[150,110,70],[120,160,220],[250,190,60],[200,90,200],
                 [80,200,200],[220,60,60],[60,160,60],[250,120,20],[150,60,20],
                 [90,60,160],[40,40,40],[170,170,120]],dtype=np.uint8)


def display_ids(xyz, max_points=100000):
    z=xyz[:,2]; ids=np.flatnonzero(z<z.min()+.6*np.ptp(z))
    if not len(ids): ids=np.arange(len(xyz))
    ids=ids[np.random.default_rng(0).permutation(len(ids))[:max_points]]
    return ids[np.argsort(z[ids],kind='stable')]


def load_predictions(files, source, split):
    from .splits import CLASS_NAMES,room_hash
    result={}; common=None
    n=json.loads((source/'metadata.json').read_text())['num_points']
    for item in files:
        name,path=item.split('=',1)
        if name in result or name not in ('scratch','dino_only','geometry_only','dino_geometry'):
            raise ValueError('Provide one prediction file for each declared condition')
        with np.load(path,allow_pickle=False) as value:
            meta=json.loads(str(value['metadata']));pred=value['prediction'].copy();ids=value['point_ids']
            if meta['room_id']!=ROOM or meta['class_names']!=CLASS_NAMES or meta['source_xyz_sha256']!=sha256(source/'xyz.npy') or meta['source_labels_sha256']!=sha256(source/'labels.npy'):
                raise ValueError('Incompatible diagnostic room/source/class mapping')
            if not np.array_equal(ids,np.arange(n)) or pred.shape!=(n,):
                raise ValueError('Diagnostic predictions must cover original point IDs in order')
            c=meta['contract']
            if c['condition']!=name or c['protocol']!=split.get('protocol','legacy_strict') or c['labeled_rooms']!=room_hash(split.get('labeled_train',split['train_pool'])) or c['pretrain_rooms']!=room_hash(split['distill_train']):
                raise ValueError('Prediction protocol/subset mismatch')
            identity={k:c[k] for k in ('protocol','split_train','pretrain_rooms','benchmark','labeled_rooms','backbone','seed','study_sha256','inputs')}
            if common is not None and identity!=common:
                raise ValueError('Incompatible prediction contracts')
            common=identity;result[name]=pred
    if set(result)!={'scratch','dino_only','geometry_only','dino_geometry'}:
        raise ValueError('All four actual prediction files are required')
    return result


def visualize(cfg,files,output):
    source=source_path(cfg['paths']['source_root'],ROOM)
    predictions=load_predictions(files,source,cfg['split'])
    xyz=np.load(source/'xyz.npy',mmap_mode='r');rgb=np.load(source/'rgb.npy',mmap_mode='r');labels=np.load(source/'labels.npy',mmap_mode='r')
    scores={name:metrics(confusion_matrix(labels,pred)) for name,pred in predictions.items()}
    changes={}
    for baseline in ('scratch','dino_only'):
        changes[baseline]={c:{key:scores['dino_geometry']['per_class'][c][key]-scores[baseline]['per_class'][c][key]
                             for key in ('tp','fp','fn','iou','recall')} for c in scores[baseline]['per_class']}
    ids=display_ids(xyz)
    membership=dict(eligible_train=ROOM in cfg['split']['train_pool'],pretrain=ROOM in cfg['split']['distill_train'],
                    labeled=ROOM in cfg['split'].get('labeled_train',cfg['split']['train_pool']))
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    result=dict(room_id=ROOM,interpretation='training-pool case study, not held-out generalization',membership=membership,
                point_id_selection='seed 0; top XY view below 60% height; at most 100000; stable height draw order',
                metrics_scope='all original room points',scores=scores,signed_joint_minus_baseline=changes)
    (output/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n');np.save(output/'display_point_ids.npy',ids)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(20,10))
    panels=[('RGB',rgb[ids]/255.),('Ground truth',PALETTE[labels[ids]]/255.)]
    panels += [(name,PALETTE[pred[ids]]/255.) for name,pred in predictions.items()]
    for baseline in ('scratch','dino_only'):
        delta=(predictions['dino_geometry'][ids]==labels[ids]).astype(int)-(predictions[baseline][ids]==labels[ids]).astype(int)
        colors=np.array([[.8,.2,.2],[.7,.7,.7],[.1,.6,.3]])[delta+1]
        panels.append((f'joint − {baseline}: red worse / green better',colors))
    for ax,(name,colors) in zip(axes.flat,panels):
        ax.scatter(xyz[ids,0],xyz[ids,1],c=colors,s=.4,rasterized=True)
        ax.set_title(name);ax.set_aspect('equal');ax.axis('off')
    fig.suptitle(f'{ROOM} — training-pool diagnostic; pretrain={membership["pretrain"]}, labeled={membership["labeled"]}')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)
    return result
