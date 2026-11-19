"""Deterministic original-point evaluation shared by selection and benchmark."""
import json
from pathlib import Path
import numpy as np
import torch
from .splits import CLASS_NAMES


def confusion_matrix(labels, prediction):
    labels, prediction = np.asarray(labels), np.asarray(prediction)
    if labels.shape != prediction.shape or labels.ndim != 1 or prediction.dtype.kind not in 'iu' or labels.dtype.kind not in 'iu':
        raise ValueError('Metrics require matching flat integer arrays')
    if np.any((prediction < 0) | (prediction >= 13)) or np.any((labels < -1) | (labels >= 13)):
        raise ValueError('Invalid semantic class ID')
    valid = labels != -1
    return np.bincount(13*labels[valid]+prediction[valid], minlength=169).reshape(13,13)


def metrics(matrix):
    tp = matrix.diagonal(); support = matrix.sum(1); fp = matrix.sum(0)-tp; fn = support-tp
    union = tp+fp+fn
    iou = np.divide(tp,union,out=np.zeros(13,dtype=float),where=union>0)
    recall = np.divide(tp,support,out=np.zeros(13,dtype=float),where=support>0)
    return dict(miou_13=float(iou.mean()), overall_accuracy=float(tp.sum()/max(1,matrix.sum())),
        confusion=matrix.tolist(), evaluated_points=int(matrix.sum()), ignore_index=-1,
        absent_policy='zero in 13-class means', per_class={name:dict(tp=int(tp[i]),fp=int(fp[i]),fn=int(fn[i]),
            support=int(support[i]),iou=float(iou[i]),recall=float(recall[i]),absent_support=bool(support[i]==0)) for i,name in enumerate(CLASS_NAMES)})


@torch.inference_mode()
def infer_room(model, sample):
    if sample['smoke'] or sample['coverage_fraction'] != 1:
        raise ValueError('Full-room evaluation rejects sampled coverage')
    model.eval()
    n = sample['original_num_points']
    prediction = np.empty(n,dtype=np.int64); visits = np.zeros(n,dtype=np.uint8)
    device = next(model.parameters()).device
    for fragment in sample['fragment_list']:
        ids = fragment['point_ids'].numpy()
        if np.any(ids<0) or np.any(ids>=n) or len(np.unique(ids))!=len(ids) or np.any(visits[ids]):
            raise ValueError('Evaluation point IDs overlap or are invalid')
        batch = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in fragment.items()}
        logits = model(batch)['seg_logits']
        if logits.shape != (len(ids),13) or not torch.isfinite(logits).all():
            raise ValueError('Invalid segmentation logits')
        prediction[ids] = logits.argmax(1).cpu().numpy(); visits[ids] += 1
    if not np.all(visits==1) or not np.array_equal(sample['original_point_ids'],np.arange(n)):
        raise ValueError('Incomplete original-point evaluation coverage')
    return prediction


def evaluate(model, dataset, output=None, contract=None, role='area5_validation', *, output_reserved=False):
    matrix = np.zeros((13,13),dtype=np.int64); rooms = []
    if output:
        output = Path(output)
        if not output_reserved:
            output.mkdir(parents=True, exist_ok=False)
    for i,room in enumerate(dataset.room_ids):
        sample = dataset[i]
        pred = infer_room(model,sample)
        matrix += confusion_matrix(sample['segment'],pred)
        rooms.append(dict(room_id=room,points=len(pred),coverage=1.))
        if output:
            from .cache import sha256
            source = dataset._room_path(room)
            record = dict(contract=contract, room_id=room, role=role, class_names=CLASS_NAMES,
                          source_xyz_sha256=sha256(source/'xyz.npy'),source_labels_sha256=sha256(source/'labels.npy'))
            np.savez(output/(room.replace('/','__')+'.npz'),prediction=pred,point_ids=np.arange(len(pred)),metadata=json.dumps(record))
    result = dict(metrics(matrix),rooms=rooms,role=role,contract=contract)
    if output:
        (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
