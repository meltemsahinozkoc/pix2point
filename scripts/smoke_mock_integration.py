"""MOCK end-to-end integration smoke test (software check only; mock teacher, not a result).

    python scripts/smoke_mock_integration.py [--distill-steps 30] [--finetune-steps 30] [--device cuda]

S3DIS blocks -> DGCNNDistill vs mock 384-d targets (masked cosine) -> encoder checkpoint ->
DGCNNSeg fine-tuning (cross-entropy) -> predictions on a block from another room.
Writes docs/mock_integration_smoke/{summary.json,prediction_MOCK.png}.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / p) for p in ("src/models", "src/data", "src/mock", "src/viz")]
import dgcnn  # noqa: E402
import distill  # noqa: E402
import mock_teacher  # noqa: E402
import s3dis  # noqa: E402
import seg_viz  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--distill-steps", type=int, default=30)
ap.add_argument("--finetune-steps", type=int, default=30)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--points", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default=str(REPO / "docs/mock_integration_smoke"))
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = a.device
TRAIN_ROOM, PRED_ROOM = ("Area_1", "office_1"), ("Area_1", "office_2")
ZERO_VALID_STEP = 5


def blocks(room, targets, seeds):
    feats, labels, tgt, valid, idx = [], [], [], [], []
    for s in seeds:
        f, y, info = s3dis.make_sample(room, n=a.points, seed=s)
        t, v = targets.gather(info["indices"])
        feats.append(f); labels.append(y); tgt.append(t); valid.append(v); idx.append(info["indices"])
    return (dgcnn.to_model_input(np.stack(feats)), torch.from_numpy(np.stack(labels)),
            torch.from_numpy(np.stack(tgt)), torch.from_numpy(np.stack(valid)), np.stack(idx))


root = s3dis.find_root()
room = s3dis.load_room(root, *TRAIN_ROOM)
targets = mock_teacher.mock_room_targets(room, seed=a.seed)
assert targets.source == "mock"
pool = [blocks(room, targets, range(i * a.batch, (i + 1) * a.batch)) for i in range(2)]
print(f"device={dev} x={tuple(pool[0][0].shape)} target={tuple(pool[0][2].shape)} "
      f"valid fraction={float(pool[0][3].float().mean()):.3f}")

model = distill.DGCNNDistill().to(dev).train()
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
d_loss, skipped, t0 = [], 0, time.time()
for step in range(a.distill_steps):
    x, _, tgt, valid, _ = pool[step % 2]
    if step == ZERO_VALID_STEP:
        valid = torch.zeros_like(valid)
    opt.zero_grad(set_to_none=True)
    loss, n_valid = distill.masked_cosine_loss(model(x.to(dev)), tgt.to(dev), valid.to(dev))
    if n_valid == 0:
        skipped += 1
        continue
    loss.backward()
    opt.step()
    d_loss.append(loss.item())
distill_s = time.time() - t0

with tempfile.TemporaryDirectory() as tmp:
    ckpt_path = Path(tmp) / "encoder_mock.pt"
    distill.save_encoder(model, ckpt_path, stage="distill", teacher=targets.source, steps=a.distill_steps)
    seg = dgcnn.DGCNNSeg().to(dev)
    ckpt = distill.load_encoder(seg, ckpt_path, map_location=dev)
    ckpt_mb = ckpt_path.stat().st_size / 2**20
model.eval(); seg.eval()
with torch.no_grad():
    x0 = pool[0][0].to(dev)
    transfer_exact = bool(torch.equal(model(x0, return_embedding=True)[1], seg(x0, return_embedding=True)[1]))

seg.train()
opt = torch.optim.Adam(seg.parameters(), lr=a.lr)
f_loss, t0 = [], time.time()
for step in range(a.finetune_steps):
    x, y, *_ = pool[step % 2]
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(seg(x.to(dev)), y.to(dev))
    loss.backward()
    opt.step()
    f_loss.append(loss.item())
finetune_s = time.time() - t0

pred_room = s3dis.load_room(root, *PRED_ROOM)
xp, yp, *_ = blocks(pred_room, mock_teacher.mock_room_targets(pred_room), [0])
seg.eval()
with torch.no_grad():
    logits = seg(xp.to(dev))
pred = logits.argmax(1).cpu().numpy()[0]
out = Path(a.out)
viz = seg_viz.plot_gt_vs_pred(xp[0, :3].T.numpy(), yp[0].numpy(), pred, out / "prediction_MOCK.png",
                              title=f"MOCK smoke test, not a result: {'/'.join(PRED_ROOM)} block, "
                                    f"{a.distill_steps} mock-distill + {a.finetune_steps} fine-tune steps")

summary = dict(
    kind="MOCK integration smoke test: mock teacher targets, not DINOv2; not an experimental result",
    device=dev, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None, torch=torch.__version__,
    seed=a.seed, batch=a.batch, points=a.points, lr=a.lr, train_room="/".join(TRAIN_ROOM),
    pred_room="/".join(PRED_ROOM), teacher_source=targets.source, teacher_dim=targets.dim,
    teacher_valid_fraction_room=round(len(targets.point_index) / targets.n_points, 4),
    distill=dict(steps=a.distill_steps, updates=len(d_loss), skipped_zero_valid=skipped, seconds=round(distill_s, 2),
                 loss_first=d_loss[0], loss_last=d_loss[-1], losses=[round(v, 4) for v in d_loss]),
    checkpoint=dict(keys=sorted(ckpt), encoder_config=ckpt["encoder_config"], tensors=len(ckpt["encoder"]),
                    size_mb=round(ckpt_mb, 2), transfer_embedding_exact=transfer_exact),
    finetune=dict(steps=a.finetune_steps, seconds=round(finetune_s, 2), loss_first=f_loss[0], loss_last=f_loss[-1],
                  losses=[round(v, 4) for v in f_loss]),
    prediction=dict(logits_shape=list(logits.shape), **viz),
)
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ("distill", "finetune")}, indent=1))
print(f"distill {d_loss[0]:.4f} -> {d_loss[-1]:.4f} ({len(d_loss)} updates, {skipped} skipped); "
      f"finetune {f_loss[0]:.4f} -> {f_loss[-1]:.4f}")
