"""Prove evaluation uses the completed final epoch, with the declared fixed seed."""
import argparse
import hashlib
import json
from pathlib import Path


def verify_final_checkpoint(checkpoint, expected_epoch, expected_seed, stage):
    import torch
    checkpoint=Path(checkpoint)
    if checkpoint.name!='model_last.pth':raise ValueError('Final evaluation requires model_last.pth')
    root=checkpoint.parent.parent
    receipt=json.loads((root/'pipeline-settings.json').read_text())
    manifest=json.loads((root/'run_manifest.json').read_text())
    if receipt['stage']!=stage:raise ValueError('Checkpoint training stage differs')
    if receipt['settings']['epochs']!=expected_epoch:raise ValueError('Declared final epoch differs from training receipt')
    if receipt['settings']['SEED']!=expected_seed or manifest['seed']!=expected_seed:
        raise ValueError('Declared seed differs from training receipt/runtime')
    data=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if data.get('epoch')!=expected_epoch:
        raise ValueError(f"Final checkpoint is incomplete: epoch {data.get('epoch')} != {expected_epoch}")
    del data
    digest=hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    return dict(status='PASS',checkpoint_selection='last',checkpoint=str(checkpoint.resolve()),
                checkpoint_sha256=digest.hexdigest(),epoch=expected_epoch,seed=expected_seed,stage=stage)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('checkpoint');parser.add_argument('epoch',type=int)
    parser.add_argument('seed',type=int);parser.add_argument('stage',choices=['scratch','finetune'])
    args=parser.parse_args()
    print(json.dumps(verify_final_checkpoint(args.checkpoint,args.epoch,args.seed,args.stage)))


if __name__=='__main__':main()
