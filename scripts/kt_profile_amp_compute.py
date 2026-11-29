"""Short resident-batch diagnostic; never loads or writes campaign checkpoints."""
import gc
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
from ditr_dgcnn._vendor.models import DGCNNSeg


root = Path(__file__).resolve().parents[1]
out = root / 'logs/fresh20261108'
torch.set_num_threads(1)
free, total = torch.cuda.mem_get_info()
if free < 5.75 * 2**30:
    raise SystemExit('Insufficient headroom for independent diagnostic')
torch.cuda.set_per_process_memory_fraction(4.5 * 2**30 / total)
torch.manual_seed(0)
data = np.load(out / 'amp-profile-input.npz')
x = torch.from_numpy(data['features']).transpose(1, 2).contiguous().cuda()
y = torch.from_numpy(data['labels']).cuda()
results = {'metadata': dict(batch=8, val_batch=2, npoints=4096,
    cpu_threads=1, note='Resident real batch, concurrent campaign unchanged; not a standalone benchmark',
    tf32_override=os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'),
    cudnn_tf32=torch.backends.cudnn.allow_tf32,
    room=str(data['room']))}

for training, amp in [(True, False), (True, True), (False, False), (False, True)]:
    model = DGCNNSeg(6, 13, 20, 1024, .5).cuda().train(training)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    batch_x, batch_y = (x, y) if training else (x[:2], y[:2])
    wall = []
    events = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(10):
        if training:
            optimizer.zero_grad(set_to_none=True)
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        start_event.record()
        with torch.set_grad_enabled(training), torch.autocast('cuda', enabled=amp):
            prediction = model(batch_x)
            loss = F.cross_entropy(prediction.float(), batch_y)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
        end_event.record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        if step >= 3:
            wall.append(elapsed)
            events.append(start_event.elapsed_time(end_event) / 1000)
    key = ('train' if training else 'validation') + ('_amp' if amp else '_fp32')
    results[key] = dict(median_wall_seconds=statistics.median(wall),
        mean_wall_seconds=statistics.mean(wall), median_cuda_timeline_seconds=statistics.median(events),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        samples_seconds=wall)
    print(key, json.dumps(results[key]), flush=True)
    del prediction, loss, optimizer, scaler, model
    gc.collect()
    torch.cuda.empty_cache()

(out / 'amp-compute-profile.json').write_text(json.dumps(results, indent=2) + '\n')
print('DIAGNOSTIC_COMPLETE', flush=True)
