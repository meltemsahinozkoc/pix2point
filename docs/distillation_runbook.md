# DINOv2-S → DGCNN distillation baseline: runbook

This branch adds a 2D-to-3D feature-distillation baseline on top of the scratch DGCNN pipeline.
A frozen DINOv2-S teacher produces patch features for registered Stanford 2D-3D-S frames. These
features are projected onto S3DIS points and averaged into one target per point. The DGCNN encoder
then learns those targets with a masked cosine loss. Afterwards it is fine-tuned for 13-class
segmentation with the existing cross-entropy loop and evaluator.

```text
2D-3D-S RGB ──► frozen DINOv2-S ──► patch features (384 × 37 × 37 per frame, cached)
                                          │
S3DIS room points ─ project + depth check ┴─► per-point targets t_p = normalize(mean_v normalize(f_pv)), mask, view counts
                                          │
XYZRGB block ──► DGCNN encoder (256) ──► 1×1 conv (384) ──► masked cosine loss      [distillation]
XYZRGB block ──► same encoder (256) ──► existing 13-class classifier ──► CE           [fine-tuning]
```

Inference uses XYZRGB only. The teacher, the images and the projection head are not used at test time.

## Status

| Stage | State |
|---|---|
| Code, configs, tests | Done on this branch. KT_CPU: 69 passed, 2 skipped |
| Data on KT2 | S3DIS v1.2 + 2D-3D-S Area 3 frames, SHA256-verified (see Data) |
| Registration check (real) | Done: `w2c_opencv`, median depth error 1–13 mm (see Registration check) |
| Teacher features (real) | Done: 3,704 Area 3 frames, 384×37×37 each, 794 s |
| Teacher targets (real) | Done: 21 rooms, 18,460,337 points, 94.0% valid; recomputation and reprojection checks pass |
| Distillation (real) | Done: `runs/distill-area3-seed0`, 3,000 updates; cosine 0.630 → 0.827 (train blocks), 0.696 → 0.739 (held-out val rooms) |
| Fine-tuning, scratch control (real) | Done: `runs/finetune-scratch-25-seed0`, best val mIoU 39.64% (epoch 23/30) |
| Fine-tuning, distilled init (real) | Done: `runs/finetune-distilled-area3-25-seed0`, best val mIoU 44.19% (epoch 29/30). Separate eval-only rerun of `best.pt` reproduces 0.441910 exactly |
| Results package | `docs/results/2026-10-22-distill-pilot/` (configs, provenance, logs, metrics, figures, checkpoint SHA256). Checkpoints stay on KT2 |

## What was added

| Path | Purpose |
|---|---|
| `src/distillation/teacher.py` | Frozen DINOv2-S (`torch.hub facebookresearch/dinov2:dinov2_vits14`), preprocessing record, pixel→patch mapping, per-room feature cache |
| `src/distillation/stanford2d3ds.py` | 2D-3D-S frame discovery, pose/depth/RGB loading, projection under an explicit camera convention, visibility tests |
| `src/distillation/registration.py`, `scripts/check_registration.py` | Goal A check: which convention, depth agreement, colour agreement, overlay images |
| `src/distillation/targets.py` | Target construction (normalised mean, direct patch assignment), cache, alignment-checked loader |
| `src/distillation/pipeline.py` | Extraction and target building over manifest rooms |
| `src/distillation/model.py`, `loss.py`, `trainer.py` | Student (unchanged encoder + `Conv1d(256, 384, 1)`), masked cosine loss, distillation loop |
| `src/distillation/finetune.py` | Fine-tuning from a distilled encoder, or from scratch with `init_encoder: null` |
| `scripts/{extract_teacher_features,build_teacher_targets,train_distill,finetune_distilled,export_predictions,report_distill}.py` | CLIs |
| `configs_exp/distill-pilot/` | Pilot configs |
| `tests/test_distillation.py` | Teacher shape/frozen/determinism, patch mapping, projection, single/multi-view means, masks, loss, gradients, checkpoints, synthetic end-to-end |

The only change to existing code: `baseline.common.NAS_ROOT` can be overridden with
`PIX2POINT_NAS_ROOT`, for servers without `/home/nas3`. The default and all existing behaviour are unchanged.

## Design decisions

- **Point identity.** Target row *i* is raw point *i* of the S3DIS room cache (`xyz.npy`), which uses
  annotation-file concatenation order. This is not whole-room TXT order. Each target cache stores the
  SHA256 of the `xyz.npy` it was built from, and `TargetStore` refuses to load targets for any other
  point array. During distillation, the indices from `s3dis.make_sample` select both the student input
  and the targets.
- **Camera convention.** The 2D-3D-S README does not say whether `camera_rt_matrix` is world→camera, or
  which camera axes it uses. Projection therefore takes an explicit convention: `w2c_opencv`, `w2c_opengl`,
  `c2w_opencv` or `c2w_opengl`. `check_registration.py` measures the four conventions on real frames,
  and the teacher config records the one chosen.
- **Visibility.** A view is valid for a point when all of these hold: the point is in front of the camera,
  it projects inside the image, the depth pixel is present (2D-3D-S marks missing depth as 65535), and
  |z_cam − depth| ≤ `depth_tolerance_m` (0.1 m). The tolerance was fixed before looking at the data.
  Candidate views are the frames of the point's own room.
- **Teacher input.** RGB frames are resized from 1080×1080 to 518×518 with bicubic resampling and no crop,
  then ImageNet-normalised. This gives DINOv2's native 37×37 grid. Only `x_norm_patchtokens` are kept.
  Pixel (u, v) maps to patch (⌊v·518/1080/14⌋, ⌊u·518/1080/14⌋). Features are cached as float16.
- **Aggregation.** t_p = normalize(mean_v normalize(f_pv)). With one view, the target is that view's
  normalised feature. A point with no valid view is invalid. A point whose unit vectors average to
  (near) zero is also invalid, because its direction is undefined; these are counted
  (`degenerate_mean_points`). Labels are never read.
- **Loss.** mean(1 − cos) over valid points only. A batch with no valid point skips the optimizer step,
  and is counted as `zero_valid_steps`.
- **Fine-tuning control.** `finetune-scratch-25.json` runs the same code with `init_encoder: null`. It uses
  the same seed, room subset, sampler and update count as the distilled run, so the two differ only in
  encoder initialisation. The training loop matches `baseline.runner`, and evaluation is
  `baseline.runner.evaluate` itself.
- **Splits.** Distillation uses `train_pool` rooms of the configured Areas, without labels. Validation rooms
  of those Areas serve only as a held-out cosine monitor. Fine-tuning uses the manifest's 25% labelled
  subset and selects checkpoints on the 42 validation rooms. Area 5 is never prepared, read or evaluated.
  The scripts refuse it without `--allow-test`.

## Environment (KT2)

```bash
export PIX2POINT_NAS_ROOT=/home/work/minki/pix2point_data
export TORCH_HOME=/home/work/minki/pix2point_data/torch_home
cd /home/work/minki/pix2point
python -m venv --system-site-packages .venv      # reuses the server's torch/CUDA build
.venv/bin/pip install pytest pandas matplotlib   # only if missing
.venv/bin/python -m pytest -q
```

The teacher loads `facebookresearch/dinov2:main` through `torch.hub` with `skip_validation=True`, so a
pre-filled cache needs no network access. On KT2 and KT_CPU only `/home/work/minki` is shared (NFS);
each host's `~/.cache` is local. Every job therefore sets
`TORCH_HOME=/home/work/minki/pix2point_data/torch_home`. That directory holds
`hub/facebookresearch_dinov2_main` (code commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, recorded in
`.source_commit`) and `hub/checkpoints/dinov2_vits14_pretrain.pth` (SHA256 `b938bf1b…a29aef60cd9`).
The feature cache records both. On a machine with internet access, a plain
`torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")` fills the same cache.

## Data

Both datasets are on the public ETH Zurich mirrors:

```bash
D=$PIX2POINT_NAS_ROOT
mkdir -p $D/S3DIS/downloads $D/Stanford2D3DS
curl -fL -C - -o $D/S3DIS/downloads/Stanford3dDataset_v1.2.zip https://cvg-data.inf.ethz.ch/s3dis/Stanford3dDataset_v1.2.zip
unzip -n $D/S3DIS/downloads/Stanford3dDataset_v1.2.zip -d $D/S3DIS
# 2D-3D-S Area 1 without global_xyz (30 GB). Stream it and keep only perspective rgb/depth/pose.
curl -fL https://cvg-data.inf.ethz.ch/2d3ds/no_xyz/area_1_no_xyz.tar \
  | tar -x -C $D/Stanford2D3DS --wildcards '*area_1/data/rgb/*' '*area_1/data/depth/*' '*area_1/data/pose/*'
```

Use the non-aligned `Stanford3dDataset_v1.2`, as the existing baseline does. The registration check
decides whether its coordinates match the 2D-3D-S poses.

**What was done on KT2 (2026-10-22).** KT2 and KT_CPU could not reach the ETH mirror, and their
connections to Hugging Face and dl.fbaipublicfiles.com were reset or timed out. The archives were
therefore downloaded on a workstation in parallel 256 MB ranges and copied to KT2 over parallel `scp`.
They were then verified by SHA256 on the server:

| File | Bytes | SHA256 |
|---|---:|---|
| `Stanford3dDataset_v1.2.zip` (ETH) | 5,149,528,258 | `089a94adb7576f7c4593f9869c84c6f3fa5135e160b8e117107011d8d96dabda` |
| `area_3_no_xyz.tar` (ETH), filtered to `area_3/data/{rgb,depth,pose}` + `area_3/3d/{camera_to_room.json,pointcloud.mat}` → `area_3_frames.tar` | 13,800,714,240 → 4,930,140,160 | filtered: `e7f08ab880d7007e2cc2d5e83d525c9db3225d805bd57bae04e454a2e518d160` |

The first pilot uses Area 3 (13.8 GB, 3,704 perspective frames, 21 rooms with frames), not Area 1
(32.7 GB). Area 3 S3DIS rooms without any frame: `hallway_5`, `storage_2`. The KT2 split is identical
to the team manifest, room for room (162 train-pool / 42 val / 41 labelled / 68 test). Only the
recorded `data_root` differs.

## Registration check (real data, Area 3)

`scripts/check_registration.py` on `office_3`, `conferenceRoom_1` and `hallway_1` used 6 views each,
200k sampled points and a 0.1 m tolerance. Output: `runs/registration-area3/report.json` and overlays.

| Convention | Depth-consistent / has-depth | Median \|z − depth\| | Point vs image colour diff / shuffled | Centre = `camera_location` |
|---|---|---|---|---|
| `w2c_opencv` | 0.70 / 0.95 / 0.82 | 1–13 mm | 0.58 / 0.54 / 0.39 | yes (all views) |
| `w2c_opengl` | 0.10 / 0.05 / 0.04 | 0.1–2 m | 0.97 / 1.18 / 0.96 | yes |
| `c2w_*` | 0 | — | — | no |

`camera_rt_matrix` is world→camera in OpenCV axes, and S3DIS v1.2 (non-aligned) shares the 2D-3D-S
world frame. The teacher configs use `w2c_opencv`. The same check confirmed that annotation order and
whole-room TXT order differ in `office_3` and `conferenceRoom_1`, with the same rows in another order.
That is why targets are keyed to the room cache order.

## Pipeline commands

```bash
P=.venv/bin/python; C=configs_exp/distill-pilot
# 0. Room caches and the fixed split (existing tool; Area 5 is not cached). CPU.
$P scripts/prepare_baseline.py --config $C/baseline-scratch-25-kt2.json
# 1. Registration check (CPU): pick the camera convention, then set it in teacher-area3.json (verified: w2c_opencv).
$P scripts/check_registration.py --stanford2d3ds-root $D/Stanford2D3DS --cache-root $D/S3DIS/pix2point-cache \
   --s3dis-root $D/S3DIS/Stanford3dDataset_v1.2 --room Area_3/office_3 --room Area_3/conferenceRoom_1 --room Area_3/hallway_1 --out runs/registration-area3
# 2. Teacher features (GPU), 3. targets (GPU or --device cpu)
CUDA_VISIBLE_DEVICES=0 $P scripts/extract_teacher_features.py --config $C/teacher-area3.json
CUDA_VISIBLE_DEVICES=0 $P scripts/build_teacher_targets.py --config $C/teacher-area3.json
# 4. Distillation, 5. fine-tuning (distilled and matched scratch control)
CUDA_VISIBLE_DEVICES=0 $P scripts/train_distill.py --config $C/distill-area3.json
CUDA_VISIBLE_DEVICES=0 $P scripts/finetune_distilled.py --config $C/finetune-distilled-area3-25.json
CUDA_VISIBLE_DEVICES=1 $P scripts/finetune_distilled.py --config $C/finetune-scratch-25.json
# 6. Validation re-evaluation of a checkpoint, example predictions, report figures
$P scripts/finetune_distilled.py --config $C/finetune-distilled-area3-25.json --eval-only runs/finetune-distilled-area3-25-seed0/best.pt --output-dir runs/eval-distilled-area3-25-val
$P scripts/export_predictions.py --run runs/finetune-distilled-area3-25-seed0 --out runs/pred-distilled-area3-25
$P scripts/export_predictions.py --run runs/finetune-scratch-25-seed0 --out runs/pred-scratch-25
$P scripts/report_distill.py --distill-run runs/distill-area3-seed0 \
   --finetune-run distilled=runs/finetune-distilled-area3-25-seed0 --finetune-run scratch=runs/finetune-scratch-25-seed0 \
   --predictions distilled=runs/pred-distilled-area3-25 --predictions scratch=runs/pred-scratch-25 --out runs/report-distill-pilot
```

Every run directory is fresh, and existing directories are refused. Feature and target caches skip rooms
that are already cached, and they never overwrite.

## Outputs

| Location | Contents |
|---|---|
| `feature_root/rooms/<Area>/<room>/` | `features.npy` (V, 384, 37, 37) float16, `views.json` (view ids, image sizes, teacher and preprocessing, SHA256) |
| `target_root/rooms/<Area>/<room>/` | `target.npy` (N, 384) float16, `valid.npy`, `n_views.npy`, `obs_point/obs_view/obs_uv/obs_patch.npy` (one row per valid point–view pair), `metadata.json` (coverage, view-count histogram, per-view counts, convention, tolerance, source hashes) |
| `runs/distill-*/` | `steps.jsonl` (loss per update), `epochs.jsonl` (loss, cosine, sampled valid fraction, gradient norms, held-out cosine), `rooms.json` (rooms used and target coverage), `last.pt`, `encoder.pt`, `config.json`, `provenance.json` |
| `runs/finetune-*/` | `epochs.jsonl`, `validation.json` (mIoU, per-class IoU, accuracy, confusion), `best.pt`, `last.pt`, provenance including the loaded encoder's SHA256 |
| `runs/report-distill-pilot/` | `distill_curves.png`, `finetune_curves.png`, `metrics.md`/`metrics.json`, `pred_*.png` |

## Pilot budget

| | Distillation | Fine-tuning |
|---|---|---|
| Rooms | Area 3 `train_pool` rooms with registered frames (18 in the pool, minus rooms without frames) | 25% labelled subset (41 rooms); validation on all 42 val rooms |
| Updates | 30 epochs × 100 × batch 4 | 30 epochs × 100 × batch 4 (same as `scratch-25`) |
| Optimiser | Adam, lr 1e-3 | Adam, lr 1e-3 |
| Points / k / graph | 1024 / 20 / dynamic | 1024 / 20 / dynamic |
| Seed | 0 | 0 |

## Pilot results (Area 3 distillation, 25% labels, seed 0)

All numbers are computed over the 42 validation rooms (39,241,568 raw points, every point counted once).
Area 5 was not used. Files are in `docs/results/2026-10-22-distill-pilot/`.

| | Scratch control | Distilled init |
|---|---:|---:|
| Best val mIoU (epoch) | 39.64% (23) | **44.19% (29)** |
| Point accuracy at best epoch | 74.18% | 76.00% |
| Mean val mIoU, all 30 epochs | 32.41% | 38.48% |
| Mean val mIoU, epochs 21–30 | 36.14% | 39.37% |
| Epochs where this run is higher | 1 / 30 | 29 / 30 |
| val mIoU at epoch 1 / 30 | 18.29% / 35.66% | 33.64% / 37.01% |
| Train loss at epoch 1 / 30 | 1.258 / 0.409 | 1.017 / 0.330 |

Per-class IoU at the best epoch (distilled / scratch): ceiling 93.68 / 89.47, floor 95.16 / 89.04,
wall 65.84 / 63.34, beam 40.62 / 17.67, column 2.74 / 0.90, window 33.08 / 30.26, door 60.19 / 56.13,
table 46.09 / 43.25, chair 38.67 / 37.86, sofa 0.14 / 0.14, bookcase 25.23 / 23.71, board 31.78 / 22.53,
clutter 41.27 / 41.01.

Distillation itself: masked cosine loss 0.370 → 0.173 over 3,000 updates. Mean cosine to the teacher
rose from 0.630 to 0.827 on training blocks. On every point of the 5 held-out Area 3 validation rooms
it went from 0.696 to 0.739, and stayed between 0.70 and 0.74 from epoch 5 on.

Figures: `report/finetune_curves.png`, `report/distill_curves.png`, `report/pred_*.png` (GT vs
prediction top views of Area_1/hallway_2 and Area_1/office_10), `targets/targets_pca_Area_3_office_3.png`,
`registration/*.jpg`.

Validation mIoU moves by up to about 5 points from epoch to epoch in both runs, so the best-epoch
numbers carry selection noise. The per-epoch comparison (29 of 30 epochs higher, +3.2 points over the
last 10) is the more robust signal. It is still one seed and one distillation Area.

Runtime on KT2 (A100 shared with other jobs): features 13 min, targets about 10 min, distillation 87 min,
each fine-tune 30 × ~5–6 min including full validation every epoch. Peak GPU memory per process
1.1–3.8 GB.

## Known limitations

- The pilot distils only on Area 3 and uses one seed. It shows that the pipeline works and that
  distilled initialisation helped in this run; it does not establish the size of the effect.
- Candidate views are restricted to the point's own room. Points seen only through doors from other rooms
  get no target.
- Direct patch assignment at a 37×37 grid gives each patch about 29×29 original pixels, so thin
  structures share a patch with their background. Bilinear assignment, view selection and reliability
  weighting are optional P2 policies in src/distillation/p2.py. The default config remains direct assignment and a uniform mean. See docs/p2_methods.md.
- `torch.use_deterministic_algorithms(True)` makes training replayable on the same hardware and software.
  Target building uses `index_add_`, which on CUDA can differ in the last float bits between runs.

## Remaining work

- Repeat both fine-tunes with more seeds (1, 2) to measure the variance of the gap.
- Distil on more 2D-3D-S Areas (1, 2, 4, 6; Area 5 stays excluded) so the student sees more rooms.
- P2 policies are config switches, not the default run. The method grid is written by scripts/write_p2_ablation_configs.py and is not launched by that script.
- Code review (2026-10-22) follow-up: `src/distillation` copies parts of `baseline.runner` (seeding and
  torch-setting restore, cache hash check, block batching). Moving them into shared `baseline` helpers
  would keep the scratch and distilled paths from drifting apart. This was left for team agreement,
  because it changes the team's module.
