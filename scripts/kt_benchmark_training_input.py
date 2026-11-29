"""Read-only throughput diagnostic; production runs and checkpoints are untouched."""
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from ditr_dgcnn._vendor.data.s3dis import Room,make_sample as old_sample
from ditr_dgcnn.sampling import make_sample as new_sample
from ditr_dgcnn._vendor import models

ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9')
split=json.loads((ROOT/'splits/area5-label25-subset0.json').read_text())
rooms=sorted(split['distill_train'],key=lambda r:json.loads((ROOT/'room_arrays'/r/'metadata.json').read_text())['num_points'])
chosen=[rooms[int(i)] for i in np.linspace(0,len(rooms)-1,12)]


class Inputs(Dataset):
    def __init__(self,kind,fast):self.kind=kind;self.fast=fast;self.loaded={}
    def __len__(self):return 256
    def __getitem__(self,index):
        room_id=chosen[index%len(chosen)]
        if room_id not in self.loaded:
            p=ROOT/'room_arrays'/room_id
            a={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ('xyz','rgb','labels','instance')}
            area,name=room_id.split('/');room=Room(area,name,**a)
            teacher=np.load(ROOT/'teacher/baseline'/room_id/'teacher_features.npy',mmap_mode='r') if self.kind=='distill' else None
            mask=np.load(ROOT/'teacher/baseline'/room_id/'valid_mask.npy',mmap_mode='r') if teacher is not None else None
            self.loaded[room_id]=(room,teacher,mask)
        room,teacher,mask=self.loaded[room_id]
        f,y,info=(new_sample if self.fast else old_sample)(room,n=4096,seed=index)
        result={'x':torch.from_numpy(f),'y':torch.from_numpy(np.asarray(y,np.int64))}
        if teacher is not None:
            result['target']=torch.from_numpy(np.asarray(teacher[info['indices']],np.float32))
            result['valid']=torch.from_numpy(np.asarray(mask[info['indices']]))
        return result


torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
results={}
for kind in ('supervised','distill'):
    for fast in (False,True):
        key=kind+('_indexed' if fast else '_original')
        loader=DataLoader(Inputs(kind,fast),batch_size=8,num_workers=4,pin_memory=True,persistent_workers=True)
        model=(models.DGCNNSeg(6,13,20,1024,.5) if kind=='supervised' else models.DGCNNDistill(6,20,1024,384)).cuda().train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        iterator=iter(loader);start=time.perf_counter();waits=[];steps=[];compute=[]
        for batchno in range(32):
            tick=time.perf_counter();batch=next(iterator);ready=time.perf_counter()
            batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True);out=model(batch['x'].transpose(1,2).contiguous())
            if kind=='supervised':loss=F.cross_entropy(out,batch['y'])
            else:
                valid=batch['valid'];prediction=out.transpose(1,2)
                loss=(1-F.cosine_similarity(prediction[valid],batch['target'][valid],dim=1)).mean()
            loss.backward();optimizer.step();torch.cuda.synchronize();end=time.perf_counter()
            if batchno>=8:waits.append(ready-tick);steps.append(end-tick);compute.append(end-ready)
        results[key]=dict(steady_step_seconds=float(np.mean(steps)),data_wait_seconds=float(np.mean(waits)),
                         compute_seconds=float(np.mean(compute)),total_seconds=time.perf_counter()-start,
                         batch_size=8,npoints=4096,workers=4,precision='FP32',rooms=chosen)
        print(json.dumps(dict(stage='input-throughput',case=key,**results[key])),flush=True)
        iterator._shutdown_workers();del iterator,loader,model,optimizer,batch,out,loss;torch.cuda.empty_cache()
Path(__file__).resolve().parents[1].joinpath('logs/training-input-throughput.json').write_text(json.dumps(results,indent=2)+'\n')
