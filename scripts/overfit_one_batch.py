"""One-batch overfit smoke test: DGCNN on 4 real S3DIS blocks (Area_1/office_1). Not a training pipeline.

    python scripts/overfit_one_batch.py [--steps 200] [--device cuda|cpu|mps]

Writes docs/stage2_overfit/{summary.json,loss_curve.png}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src/models"), str(REPO / "src/data")]
import dgcnn  # noqa: E402
import s3dis  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default=None)
ap.add_argument("--out", default=str(REPO / "docs/stage2_overfit"))
a = ap.parse_args()

dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(a.seed)
if dev == "cuda":
    torch.cuda.manual_seed_all(a.seed)

root = s3dis.find_root()
room = s3dis.load_room(root, "Area_1", "office_1")
samples = [s3dis.make_sample(room, n=1024, block=1.5, voxel=0.02, seed=s) for s in range(a.batch)]  # existing conventions
x = dgcnn.to_model_input(np.stack([s[0] for s in samples])).to(dev)         # (B, 6, N)
y = torch.from_numpy(np.stack([s[1] for s in samples])).to(dev)             # (B, N)
print(f"device={dev} x={tuple(x.shape)} y={tuple(y.shape)} classes in batch={np.unique(y.cpu()).tolist()}")

model = dgcnn.DGCNNSeg().to(dev).train()
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
losses, t0 = [], time.time()
for step in range(a.steps):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step % 20 == 0 or step == a.steps - 1:
        print(f"step {step:4d}  loss {losses[-1]:.4f}")
if dev == "cuda":
    torch.cuda.synchronize()
train_s = time.time() - t0

model.eval()
with torch.no_grad():
    logits = model(x)
    eval_loss = F.cross_entropy(logits, y).item()
    pred = logits.argmax(1)
    acc = (pred == y).float().mean().item()
    t1 = time.time()
    model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.time() - t1) * 1000

summary = dict(device=dev, torch=torch.__version__, params=dgcnn.count_parameters(model), batch=a.batch, points=1024, k=20,
               steps=a.steps, lr=a.lr, seed=a.seed, train_seconds=round(train_s, 1), eval_forward_ms=round(infer_ms, 1),
               loss_first=losses[0], loss_min=min(losses), loss_last=losses[-1], eval_mode_loss=eval_loss,
               eval_mode_point_accuracy=acc, majority_class_accuracy=float(np.bincount(y.cpu().flatten()).max() / y.numel()),
               losses=[round(l, 4) for l in losses])
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4.5, 3))
ax.plot(losses); ax.set(yscale="log", xlabel="step", ylabel="cross-entropy", title=f"one-batch overfit ({dev}, B={a.batch}, N=1024)")
ax.axhline(np.log(13), ls=":", c="gray"); ax.text(len(losses) * .5, np.log(13) * 1.05, "ln 13", color="gray", fontsize=8)
plt.tight_layout(); fig.savefig(out / "loss_curve.png", dpi=110)
print({k: v for k, v in summary.items() if k != "losses"})
