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
| Code, configs, tests | Done on this branch |
| Synthetic smoke test (`tests/test_distillation.py`) | Written; run on the server before real data |
| Real-data registration check, extraction, targets, distillation, fine-tuning | **Not run yet.** No real-data result exists until the run directories below are filled |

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
cd /home/work/minki/pix2point
python -m venv --system-site-packages .venv      # reuses the server's torch/CUDA build
.venv/bin/pip install pytest pandas matplotlib   # only if missing
.venv/bin/python -m pytest -q
```

The DINOv2 code and weights are fetched once by `torch.hub`, from GitHub and dl.fbaipublicfiles.com,
into `~/.cache/torch/hub`. The weight SHA256 is recorded in the feature cache.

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

## Pipeline commands

```bash
P=.venv/bin/python; C=configs_exp/distill-pilot
# 0. Room caches and the fixed split (existing tool; Area 5 is not cached). CPU.
$P scripts/prepare_baseline.py --config $C/baseline-scratch-25-kt2.json
# 1. Registration check (CPU): pick the camera convention, then set it in teacher-area1.json.
$P scripts/check_registration.py --stanford2d3ds-root $D/Stanford2D3DS --cache-root $D/S3DIS/pix2point-cache \
   --s3dis-root $D/S3DIS/Stanford3dDataset_v1.2 --room Area_1/office_1 --room Area_1/hallway_1 --out runs/registration-area1
# 2. Teacher features (GPU), 3. targets (GPU or --device cpu)
CUDA_VISIBLE_DEVICES=0 $P scripts/extract_teacher_features.py --config $C/teacher-area1.json
CUDA_VISIBLE_DEVICES=0 $P scripts/build_teacher_targets.py --config $C/teacher-area1.json
# 4. Distillation, 5. fine-tuning (distilled and matched scratch control)
CUDA_VISIBLE_DEVICES=0 $P scripts/train_distill.py --config $C/distill-area1.json
CUDA_VISIBLE_DEVICES=0 $P scripts/finetune_distilled.py --config $C/finetune-distilled-25.json
CUDA_VISIBLE_DEVICES=1 $P scripts/finetune_distilled.py --config $C/finetune-scratch-25.json
# 6. Validation re-evaluation of a checkpoint, example predictions, report figures
$P scripts/finetune_distilled.py --config $C/finetune-distilled-25.json --eval-only runs/finetune-distilled-25-seed0/best.pt --output-dir runs/eval-distilled-25-val
$P scripts/export_predictions.py --run runs/finetune-distilled-25-seed0 --out runs/pred-distilled-25
$P scripts/export_predictions.py --run runs/finetune-scratch-25-seed0 --out runs/pred-scratch-25
$P scripts/report_distill.py --distill-run runs/distill-area1-seed0 \
   --finetune-run distilled=runs/finetune-distilled-25-seed0 --finetune-run scratch=runs/finetune-scratch-25-seed0 \
   --predictions distilled=runs/pred-distilled-25 --predictions scratch=runs/pred-scratch-25 --out runs/report-distill-pilot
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
| Rooms | Area 1 `train_pool` rooms with registered frames | 25% labelled subset (41 rooms); validation on all 42 val rooms |
| Updates | 30 epochs × 100 × batch 4 | 30 epochs × 100 × batch 4 (same as `scratch-25`) |
| Optimiser | Adam, lr 1e-3 | Adam, lr 1e-3 |
| Points / k / graph | 1024 / 20 / dynamic | 1024 / 20 / dynamic |
| Seed | 0 | 0 |

## Known limitations

- The pilot distils only on Area 1, so it is a working baseline and not a tuned method. One seed shows
  only that the pipeline works, not that distillation helps.
- Candidate views are restricted to the point's own room. Points seen only through doors from other rooms
  get no target.
- Direct patch assignment at a 37×37 grid gives each patch about 29×29 original pixels, so thin
  structures share a patch with their background. Bilinear assignment, view selection and reliability
  weighting are future work (P2), and are deliberately not implemented here.
- `torch.use_deterministic_algorithms(True)` makes training replayable on the same hardware and software.
  Target building uses `index_add_`, which on CUDA can differ in the last float bits between runs.

## Remaining work

Run the real-data pilot (steps 0–6), fill this file's Status table with the actual run directories and
numbers, then decide on more Areas, seeds and P2 extensions.
