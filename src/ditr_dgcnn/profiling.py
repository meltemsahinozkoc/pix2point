"""Opt-in synthetic throughput probe, never called by preflight or tests."""
import json
from pathlib import Path
import platform
import time


def profile(cfg,output):
    import torch
    from .final import initialize_runtime
    initialize_runtime()
    from .model import CachedDGCNNSegmentor
    if not torch.cuda.is_available(): raise RuntimeError('Profiling requires the target CUDA environment')
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    s=cfg['study'];b,n=s['batch_size'],s['npoints']
    model=CachedDGCNNSegmentor(k=s['k'],emb_dims=s['emb_dims'],backbone=cfg['backbone']).cuda()
    batch=dict(feat=torch.randn(b*n,6,device='cuda'),offset=torch.arange(1,b+1,device='cuda')*n,
               segment=torch.zeros(b*n,device='cuda',dtype=torch.long))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for _ in range(5):
        optimizer.zero_grad();model(batch)['loss'].backward();optimizer.step()
    torch.cuda.synchronize();update=(time.perf_counter()-start)/5
    model.eval();start=time.perf_counter()
    with torch.inference_mode():
        for _ in range(5):model(batch)
    torch.cuda.synchronize();evaluation=(time.perf_counter()-start)/5
    result=dict(scope='synthetic block probe, 5 cold-inclusive iterations; not full-room throughput',
                update_seconds=update,evaluation_batch_seconds=evaluation,peak_memory_bytes=torch.cuda.max_memory_allocated(),
                host=platform.node(),device=torch.cuda.get_device_name(),precision='float32',batch_size=b,npoints=n,backbone=cfg['backbone'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,indent=2)
    return result
