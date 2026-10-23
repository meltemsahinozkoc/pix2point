# DGCNN student: implementation and integration handoff

Owner: Meltem. Branch `mso-mt`. This page covers the student model, its heads, the checkpoint interface, and the formats the student expects from the data, teacher, and trainer components.

**Status:** the student, projection head, reference distillation loss, encoder transfer, and visualization are implemented and tested. The only distillation run so far used **mock** teacher targets, as a software check. No real DINOv2 distillation has been run, and no result here is a distillation result.

## Model

![Architecture](figures/dgcnn_architecture.png)

The figure is drawn by `scripts/plot_architecture.py` from shapes recorded during a real forward pass.

| Module | Input | Output | Parameters |
|---|---|---|---|
| `dgcnn.DGCNNEncoder` | `x` (B, 6, N) float32: xyz block-centred in metres, rgb/255 | embedding (B, 256, N) | 979,840 |
| `distill.ProjectionHead` (linear 1×1 conv) | (B, 256, N) | (B, 384, N) | 98,688 |
| `distill.DGCNNDistill` = encoder + projection | (B, 6, N) | (B, 384, N); optionally also (B, 256, N) | 1,078,528 |
| `dgcnn.DGCNNSeg` = encoder + dropout 0.5 + classifier | (B, 6, N) | logits (B, 13, N); optionally also (B, 256, N) | 983,181 |

The settings are k = 20, a 1024-d global feature, BatchNorm with LeakyReLU(0.2), and the first graph built on xyz. Requires N ≥ k. The full design notes are in the `dgcnn.py` docstring, including how it differs from the 9-channel reference DGCNN.

`dgcnn.to_model_input` converts data-side `(B, N, 6)` arrays into `(B, 6, N)`. Labels are `(B, N)` int64 in [0, 12]. Teacher targets stay channel-last, `(B, N, 384)`.

## Distillation loss (reference implementation)

`distill.masked_cosine_loss(pred, target, valid) -> (loss, n_valid)`:

- `pred` (B, 384, N), `target` (B, N, 384), `valid` (B, N) bool. Wrong layouts raise an error.
- The loss is mean(1 − cos) over valid points only. Invalid targets may hold any value, including NaN; they are excluded from both the loss and the gradient.
- When `n_valid == 0`, it returns a graph-connected zero. The trainer should skip the step and count the batch.

Minki owns the production loss. This version defines the contract and is what the tests and smoke run use.

## Encoder checkpoint

`distill.save_encoder(model, path, **meta)` works on either model and writes:

```python
{"format": "pix2point-dgcnn-encoder-v1",
 "encoder_config": {"in_channels": 6, "k": 20, "emb_dims": 1024, "knn_channels": 3},
 "encoder": <DGCNNEncoder state_dict, 48 tensors, about 3.8 MB>,
 "meta": {...}}   # free-form: stage, step, teacher source, commit, ...
```

`distill.load_encoder(seg_model, path)` checks the format and the config, including `k`, which the weights alone cannot reveal. It then loads strictly into `seg_model.encoder` and leaves the classifier untouched. The tests confirm the transferred embedding is bit-identical in eval mode.

Nick's supervised checkpoints from `proposal/nick-geometry-robustness` (`{"model": state_dict, ...}`) load into `DGCNNSeg` with `load_state_dict(ckpt["model"], strict=True)`. For the dynamic graph policy the outputs are identical. Those checkpoints live on his server and are not on this machine.

## Point identity and teacher targets

**Point ID = (area, room, point_index).** `point_index` is the row in `s3dis.load_room` order: annotation files concatenated, sorted by class name and then object index. `make_sample(...)[2]["indices"]` returns these indices for every sampled point. Block normalization (xy centred on the block, z from the room floor, rgb/255) is applied after sampling. It does not change identity, so targets are looked up by index, never by normalized coordinates.

Audit across all 272 rooms (`scripts/audit_point_order.py`, results in `point_identity/room_order_audit.csv`):

- In 269 rooms the annotation points are exactly the same rows as `<room>.txt`, with matching counts.
- **The row order matches in only 85 of the 269 rooms.** A row index from `<room>.txt` is therefore not a valid `point_index`.
- Three rooms have corrupt rows (a stray `0x10` byte): `Area_1/WC_1/WC_1.txt` and `Area_6/hallway_2/hallway_2.txt` (whole-room files only), and `Area_5/office_19/Annotations/ceiling_1.txt`. The last one makes `load_room` fail for that test room.

**Teacher target file** (`targets.RoomTargets`; one `.npz` per room at `<dir>/<Area>/<room>.npz`):

| Key | Shape / type | Meaning |
|---|---|---|
| `point_index` | (M,) int64, unique, sorted | room points that have a valid teacher target |
| `features` | (M, 384) float16/float32, finite | aggregated DINOv2-S feature per point |
| `n_points` | int | `len(load_room(...))`; checked on load to catch ordering mismatches |
| `area`, `room`, `source` | str | `source` names the producer, e.g. `dinov2_vits14` or `mock` |

Any point not listed is invalid. `RoomTargets.gather(indices)` returns `(features (n, 384), valid (n,))` for one sampled block. If correspondences were computed against another ordering of the same room, such as `<room>.txt` or a 2D-3D-S export in the same coordinate frame, `targets.indices_from_xyz(room.xyz, query_xyz)` maps them by exact 1 mm grid match. It returns −1 for points it cannot find. Duplicate positions resolve to the lowest index; this is harmless for features, since co-located points project identically.

## Training-loop integration (for the shared trainer)

```python
f, y, info = s3dis.make_sample(room, n=1024, seed=s)          # existing sampling
t, v = room_targets.gather(info["indices"])                   # (N, 384), (N,)
# stack to x (B, 6, N) via dgcnn.to_model_input, target (B, N, 384), valid (B, N)
loss, n_valid = distill.masked_cosine_loss(student(x), target, valid)
if n_valid == 0: skipped += 1; continue                         # record the count
...
distill.save_encoder(student, "encoder.pt", stage="distill", step=step, teacher=room_targets.source)
seg = dgcnn.DGCNNSeg(); distill.load_encoder(seg, "encoder.pt")  # then cross-entropy fine-tuning
```

`scripts/smoke_mock_integration.py` runs this whole sequence. `seg_viz.plot_gt_vs_pred(xyz, gt, pred, path, title)` writes a figure with ground-truth, prediction, and error panels and returns the point accuracy for the plotted points.

## Evidence on this machine

**Mock integration smoke test** (`mock_integration_smoke/`; mock targets, *not a result*). Settings: RTX 3080, B = 8, N = 1024, Adam with lr 1e-3, train room `Area_1/office_1`. Over 30 mock-distillation steps the cosine loss fell from 1.003 to 0.171: 29 updates, plus one injected zero-valid batch that was skipped. The encoder checkpoint transferred bit-exactly. Thirty fine-tuning steps took the cross-entropy from 2.62 to 0.30. Predictions on an `Area_1/office_2` block were produced as `(1, 13, 1024)`. This shows the pipeline runs end to end. It says nothing about segmentation quality.

**GPU benchmark** (`benchmark/gpu_benchmark.json`): RTX 3080 10 GB, torch 2.14 + CUDA 13.0, random inputs, 10 timed iterations after 3 warm-up ones. A train step is forward + loss + backward + Adam. The table shows the distillation model; `DGCNNSeg` timings are within about 10%.

| B × N | fp32 step (ms) | fp32 peak (GB) | fp16 AMP step (ms) | AMP peak (GB) | fp32 forward (ms) |
|---|---|---|---|---|---|
| 8 × 1024 | 20.4 | 0.98 | 15.1 | 0.53 | 9.1 |
| 16 × 1024 | 37.5 | 1.86 | 26.8 | 1.02 | 17.6 |
| 32 × 1024 | 72.2 | 3.64 | 50.9 | 2.03 | 34.5 |
| 16 × 2048 | 83.2 | 3.64 | 58.2 | 2.03 | 44.9 |
| 16 × 4096 | 210.0 | 7.26 | 157.4 | 4.62 | 135.0 |

Cost scales roughly linearly in B and slightly worse than linearly in N, because kNN is O(N²). All tested configurations fit in 10 GB. The earlier one-batch overfit check is in `stage2_overfit/`.

## Blocked on teammates

| Owner | Needed for real distillation |
|---|---|
| Nick | Registered RGB views and camera geometry in the same frame as the S3DIS v1.2 point coordinates (non-aligned; see `Area_*_alignmentAngle.txt`). Per-room correspondences as `point_index`, or as xyz in that frame, together with view IDs and visibility. The canonical split manifest, currently on his server's NAS. A decision on the three corrupt rooms. |
| Minki | Frozen DINOv2-S features aggregated into the `RoomTargets` files above, with `source` set, the valid-point fraction per room, and the production masked cosine loss (or confirmation of this one). |
| Sriram | The shared trainer, calling the interfaces above, with the zero-valid skip count, encoder checkpoints, the fine-tuning schedule, evaluation, and the validation prediction figure produced with `seg_viz`. |
