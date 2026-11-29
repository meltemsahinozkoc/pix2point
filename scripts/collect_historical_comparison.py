"""Verify historical last.pt evaluations alongside current final-epoch results."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import torch

LEGACY=[('Scratch FP32','finetune-scratch-25-seed0',None),
        ('Baseline','finetune-distilled-area3-25-seed0','distill-area3-seed0'),
        ('Random','finetune-distilled-area3-25-p2-random-seed0','distill-area3-p2-random-seed0'),
        ('Consistency','finetune-distilled-area3-25-p2-consistency-seed0','distill-area3-p2-consistency-seed0'),
        ('Bilinear','finetune-distilled-area3-25-p2-bilinear-seed0','distill-area3-p2-bilinear-seed0'),
        ('Patch reliability','finetune-distilled-area3-25-p2-patch-seed0','distill-area3-p2-patch-seed0'),
        ('Joint','finetune-distilled-area3-25-p2-joint-seed0','distill-area3-p2-joint-seed0')]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--legacy-root',type=Path,default=Path('/home/work/minki/pix2point/runs'))
    parser.add_argument('--current',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();current=json.loads(args.current.read_text());old=[];protocol=None
    for name,run,distill in LEGACY:
        root=args.legacy_root/run;checkpoint=root/'last.pt'
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        config=saved['config'];assert saved['epoch']==config['epochs']==30 and config['seed']==0
        assert config['batch_size']==4 and config['num_points']==1024 and config['steps_per_epoch']==100
        manifest=json.loads((root/'manifest.json').read_text());assert manifest['split_seed']==0
        rows=[json.loads(line) for line in (root/'epochs.jsonl').read_text().splitlines() if line.strip()]
        last=rows[-1];assert [r['epoch'] for r in rows]==list(range(1,31)) and last['epoch']==30
        validation=last['val'];assert len(validation['rooms'])==42 and validation['counted_points']==39241568
        assert all(r['coverage']==1 for r in validation['rooms'])
        if protocol is None:
            protocol=dict(teacher_scope='Area 3 only',training_pool_rooms=len(manifest['train_pool']),
                labeled_rooms=len(manifest['label_subsets']['0.25']),evaluation_rooms=42,evaluated_points=39241568,
                evaluation_areas=sorted({r.split('/')[0] for r in manifest['val']}),
                evaluation_kind='held-out validation rooms; Area 5 excluded',distill_epochs=30,
                final_epoch=30,training_batch_size=4,training_points_per_block=1024,
                distill_updates=3000,supervised_updates=3000,depth_tolerance_m=.1,seed=0)
        count=None
        if distill:
            rooms=json.loads((args.legacy_root/distill/'rooms.json').read_text())
            count=len(rooms['train_rooms']);assert all(r.startswith('Area_3/') for r in rooms['train_rooms'])
        old.append(dict(method=name,miou=last['val_mIoU'],accuracy=last['val_point_accuracy'],
            per_class_iou={r['name']:r['iou'] for r in validation['per_class']},epoch=30,seed=0,
            teacher_rooms=count,checkpoint=str(checkpoint),source_metrics=str(root/'epochs.jsonl'),
            checkpoint_selection='last',evaluation='last epoch full validation'))
        del saved
    protocol['usable_teacher_rooms']=sorted({r['teacher_rooms'] for r in old if r['teacher_rooms'] is not None})
    result=dict(generated_at_est=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        comparison_type='descriptive across different protocols; not a controlled data-size ablation',
        historical_protocol=protocol,current_protocol=dict(teacher_scope='Areas 1,2,3,4,6',
            usable_teacher_rooms=199,training_pool_rooms=204,labeled_rooms=51,evaluation_rooms=68,
            evaluated_points=78649818,evaluation_kind='Area 5 full-point benchmark',
            distill_epochs=47,final_epoch=70,training_batch_size=8,training_points_per_block=4096,
            distill_updates=76704,supervised_updates=28560,depth_tolerance_m=.2,seed=0),
        historical_results=old,current_results=current['results'],
        baseline_definition_note='Historical distilled baseline: direct patch/uniform mean; current baseline: raw bilinear/mean.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(historical_conditions=len(old),teacher_rooms=protocol['usable_teacher_rooms'],
                         labeled_rooms=protocol['labeled_rooms'],output=str(args.output))))


if __name__=='__main__':main()
