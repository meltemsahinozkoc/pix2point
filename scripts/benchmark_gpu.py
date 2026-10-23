"""GPU timing and peak memory for DGCNN train steps (forward + backward + Adam) and forward-only passes.

    python scripts/benchmark_gpu.py [--iters 10]

Random inputs (cost does not depend on values). Writes docs/benchmark/gpu_benchmark.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src/models")]
import dgcnn  # noqa: E402
import distill  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--out", default=str(REPO / "docs/benchmark/gpu_benchmark.json"))
a = ap.parse_args()
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def timed(fn):
    for _ in range(a.warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(a.iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / a.iters


def run(kind, B, N, amp):
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    model = (distill.DGCNNDistill() if kind == "distill" else dgcnn.DGCNNSeg()).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    scaler = torch.amp.GradScaler(enabled=amp)
    x = torch.randn(B, 6, N, device=dev)
    y = torch.randint(0, 13, (B, N), device=dev)
    tgt = torch.randn(B, N, distill.TEACHER_DIM, device=dev)
    valid = torch.rand(B, N, device=dev) < 0.6

    def loss_fn():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        if kind == "distill":
            return distill.masked_cosine_loss(out, tgt, valid)[0]
        return F.cross_entropy(out.float(), y)

    def step():
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss_fn()).backward()
        scaler.step(opt)
        scaler.update()

    def forward():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(x)

    row = dict(model=kind, batch=B, points=N, amp_fp16=amp)
    try:
        model.train()
        torch.cuda.reset_peak_memory_stats()
        row["train_step_ms"] = round(timed(step), 2)
        row["train_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        row["forward_ms"] = round(timed(forward), 2)
        row["forward_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        row["train_points_per_s"] = round(B * N / row["train_step_ms"] * 1000)
    except torch.cuda.OutOfMemoryError:
        row["error"] = "CUDA out of memory"
    del model, opt
    return row


rows = []
for kind in ("seg", "distill"):
    for amp in (False, True):
        for B, N in [(8, 1024), (16, 1024), (32, 1024), (8, 2048), (16, 2048), (8, 4096), (16, 4096)]:
            rows.append(run(kind, B, N, amp))
            print(rows[-1], flush=True)

p = torch.cuda.get_device_properties(0)
summary = dict(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 2), torch=torch.__version__,
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), iters=a.iters, warmup=a.warmup,
               k=20, optimizer="Adam", note="random inputs; train step = zero_grad + forward + loss + backward + Adam",
               rows=rows)
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, indent=1))
