"""Collect verified last-checkpoint scores and complete validation histories."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

CONDITIONS=[('FP32',30,'-epoch30','fp32_30_25'),('AMP',30,'-amp-fp16-epoch30','amp30_25'),
            ('FP32',70,'','scratch25'),('AMP',70,'-amp-fp16','amp25')]
CLASSES=['ceiling','floor','wall','beam','column','window','door','table','chair','sofa','bookcase','board','clutter']
PREFIX='full-main61549c9-fresh20261108-area5-label25-subset0-seed0'


def history(path,expected_epochs):
    rows=[];epoch=None
    number=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)'
    pattern=re.compile('Val result: mIoU/mAcc/allAcc '+number+'/'+number+'/'+number)
    with path.open(errors='replace') as stream:
        for line in stream:
            step=re.search(r'Train: \[(\d+)/(\d+)\]',line)
            if step:epoch=int(step.group(1))
            value=pattern.search(line)
            if value:
                if epoch is None:raise ValueError('Validation has no preceding training epoch')
                rows.append(dict(epoch=epoch,miou=float(value[1]),macc=float(value[2]),accuracy=float(value[3])))
    if [r['epoch'] for r in rows]!=list(range(1,expected_epochs+1)):
        raise ValueError(f'Incomplete or duplicated validation history: {path}')
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--runs-root',type=Path,default=Path('/home/work/minki/pix2point_data/pix2point-runs'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();logs=args.repo/'logs/fresh20261108'
    state=json.loads((logs/'state.json').read_text())
    results=[];pending=[];histories=[]
    for precision,budget,suffix,job in CONDITIONS:
        histories.append(dict(precision=precision,epochs=budget,rows=history(logs/(job+'.log'),budget)))
        folder=args.runs_root/(PREFIX+suffix)/'evaluate-scratch-test-last'
        if not (folder/'metrics.json').is_file():
            pending.append(dict(precision=precision,epochs=budget,status=state.get(job+'.eval_last',{}).get('status','WAITING')))
            continue
        metrics=json.loads((folder/'metrics.json').read_text())
        proof=json.loads((folder/'checkpoint-selection.json').read_text())
        if (metrics['status']!='PASS' or proof['status']!='PASS' or proof['checkpoint_selection']!='last'
                or proof['epoch']!=budget or proof['seed']!=0
                or Path(metrics['checkpoint']).name!='model_last.pth'
                or metrics['checkpoint']!=proof['checkpoint']
                or metrics['evaluation_context']['checkpoint_sha256']!=proof['checkpoint_sha256']):
            raise ValueError(f'Final-checkpoint identity verification failed: {folder}')
        if (len(metrics['rooms'])!=68 or set(metrics['per_class_iou'])!=set(CLASSES)
                or any(r['points']!=r['evaluated_points'] or r['coverage']!=1 for r in metrics['rooms'])
                or sum(r['evaluated_points'] for r in metrics['rooms'])!=metrics['evaluated_points']):
            raise ValueError('Evaluation does not cover all original Area 5 points')
        results.append(dict(precision=precision,epochs=budget,seed=0,miou=metrics['miou_13'],
            accuracy=metrics['overall_accuracy'],per_class_iou=metrics['per_class_iou'],
            rooms=68,evaluated_points=metrics['evaluated_points'],checkpoint=metrics['checkpoint'],
            checkpoint_sha256=proof['checkpoint_sha256'],checkpoint_selection='last',source_metrics=str(folder/'metrics.json')))
    if len({r['evaluated_points'] for r in results})>1:raise ValueError('Point counts differ between conditions')
    methods={m:{stage:state.get(m+'.'+stage,{}).get('status','WAITING')
                for stage in ['distill','finetune25','finetune25.eval_last']}
             for m in ['baseline','random','consistency','bilinear','patch_reliability','joint','baseline_d70']}
    output=dict(schema_version=1,generated_at_est=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        protocol='S3DIS Area 5; 25% labeled rooms; subset seed 0; training seed 0',
        checkpoint_selection='last',class_names=CLASSES,results=results,pending=pending,
        validation_histories=histories,method_status=methods)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(results=len(results),pending=pending,output=str(args.output))))


if __name__=='__main__':main()
