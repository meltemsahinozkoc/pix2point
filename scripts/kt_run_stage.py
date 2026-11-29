"""Expose individual existing evaluation stages without changing the team launcher."""
import argparse
from pathlib import Path
import sys
import json
import subprocess
from cached_pipeline_guard import Pipeline


def select_final_evaluation(pipeline,stage):
    training_stage=stage.removeprefix('evaluate-')
    key='SCRATCH_CHECKPOINT' if training_stage=='scratch' else 'FINETUNE_CHECKPOINT'
    pipeline.paths[key]=pipeline.outputs[training_stage]/'model/model_last.pth'
    # Keep previous best-checkpoint predictions and scores intact.
    output=pipeline.outputs[stage]
    pipeline.outputs[stage]=output.with_name(output.name+'-last')
    return pipeline.paths[key]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['evaluate-finetune','evaluate-scratch'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    # Caller sources/exports the same trusted config as run_cached_pipeline.sh.
    args.repo_root=str(repo)
    args.resume=False
    pipeline=Pipeline(args)
    checkpoint=select_final_evaluation(pipeline,args.stage)
    original_command=pipeline.command
    def evaluation_transport(argv,extra=None):
        if len(argv)>3 and list(argv[1:4])==['-m','ditr_dgcnn','test']:
            argv=[argv[0],str(repo/'scripts/kt_evaluate_synchronous.py'),*argv[3:]]
        return original_command(argv,extra)
    pipeline.command=evaluation_transport
    pipeline.preflight()
    if not args.dry_run:
        checked=subprocess.run([pipeline.python['TRAIN_PYTHON'],str(repo/'scripts/kt_final_checkpoint.py'),
            str(checkpoint),str(pipeline.settings['SUPERVISED_EPOCHS']),str(pipeline.settings['SEED']),
            args.stage.removeprefix('evaluate-')],capture_output=True,text=True,check=True)
        proof=json.loads(checked.stdout)
        output=pipeline.outputs[args.stage];output.mkdir(parents=True,exist_ok=True)
        (output/'checkpoint-selection.json').write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(dict(proof,event='verified-final-checkpoint')),flush=True)
    pipeline.execute()
    return 0


if __name__=='__main__':
    sys.exit(main())
