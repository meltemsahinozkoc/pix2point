"""Measure unchanged student models at the production batch/point settings."""
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from ditr_dgcnn._vendor import models
torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
results={}
for kind in ('scratch','distill'):
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    model=(models.DGCNNSeg(6,13,20,1024,.5) if kind=='scratch' else models.DGCNNDistill(6,20,1024,384)).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    x=torch.randn(8,6,4096,device='cuda');labels=torch.randint(0,13,(8,4096),device='cuda')
    target=F.normalize(torch.randn(8,384,4096,device='cuda'),dim=1)
    for step in range(3):
        optimizer.zero_grad(set_to_none=True);prediction=model(x)
        loss=F.cross_entropy(prediction,labels) if kind=='scratch' else (1-F.cosine_similarity(prediction,target,dim=1)).mean()
        loss.backward();optimizer.step();torch.cuda.synchronize()
    results[kind]=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start)
    print(json.dumps(dict(stage='training-memory-probe',kind=kind,**results[kind])),flush=True)
    del optimizer,model,x,labels,target,prediction,loss
Path(__file__).resolve().parents[1].joinpath('logs/training-memory-probe.json').write_text(json.dumps(results,indent=2)+'\n')
