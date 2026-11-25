# Pixels to Points (pix2point)

Distil frozen **DINOv2-S** features into **DGCNN** for S3DIS semantic segmentation. The pipeline uses the original [DINO in the Room](https://github.com/RWTHVision/ditr) trainer, our precomputed dense targets and Meltem's preserved model. Student training and inference use XYZRGB only.

## Surface-normal fine-tuning

The approved comparison tests whether predicting surface normals during supervised fine-tuning improves segmentation. Both arms update the same released DINOv2-S-distilled DGCNN with XYZRGB and the same 51 labeled rooms. The second arm adds a masked PCA-normal loss during training. All 68 Area 5 rooms are reserved for final evaluation. The training-only path has passed a bounded fixture. Run settings and results are pending. [Current experiment specification](docs/surface-normal-finetuning.md)

## Historical four-arm pretraining study

The commands in this section and the distillation workflow below document the earlier plan. Its joint DINO and normal pretraining, optional PTv3 comparison and Area 5 checkpoint selection were superseded for the current course experiment.

`configs/final/study.json` declares scratch, DINO-only, geometry-only and joint DGCNN conditions with fixed 25%/100% labeled subsets. The Area-5 profile uses the same benchmark membership for validation-based checkpoint selection and subsequent evaluation. Student inputs are XYZRGB, with normals used as auxiliary targets.

Preview the eleven seed 0, labels25 phase commands from a clean checkout. The preview needs only Python. The AWS handoff covers the local branch bundle, pinned runtime, required data files, W&B destination and per-arm launch gates. [Four-arm operator runbook](docs/final-common-split.md)

```bash
PYTHONPATH="$PWD/src" python3 -m ditr_dgcnn.comparison --dry-run
```

## Historical distillation workflow

### 1. Install the data

Download raw **`Stanford3dDataset_v1.2.zip`** from the [S3DIS ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/) and all **Stanford2D3DS no_xyz areas** from [Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf): `area_1`, `area_2`, `area_3`, `area_4`, `area_5a`, `area_5b`, `area_6`. Use original S3DIS coordinates; the separate `Aligned_Version` does not match this raw-coordinate camera pipeline. The no_xyz archives supply RGB, depth and poses; XYZRGB points come from S3DIS. Dataset access may require sign-in.

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_<1..6>/<room>/Annotations/*.txt
└── Stanford2D3DS/<area_1|area_2|area_3|area_4|area_5a|area_5b|area_6>/data/
    ├── rgb/*.png
    ├── depth/*.png
    └── pose/*.json
```

[Extraction and existing-path instructions](docs/cached_dgcnn_baseline.md#full-s3dis-protocol) are in the runbook. Fresh setup needs Linux, Python 3.11, Git, a C++ compiler, an NVIDIA GPU/driver and CUDA 12.4 `nvcc`. Prepared interpreters can be reused without a compiler.

### 2. Edit the config and run

```bash
cp configs/cached_dgcnn/full_s3dis.env.example pipeline.env
# Edit pipeline.env using the table below.
bash scripts/run_cached_pipeline.sh all --config pipeline.env --dry-run
bash scripts/run_cached_pipeline.sh all --config pipeline.env
```

| Setting | What to edit |
|---|---|
| `DB_ROOT` **required** | Replace `/path/to/your/DB` with your absolute storage path. |
| `TEST_AREA` | Held-out area `1`–`6`; default `5` gives a **204-room training pool / 68 held-out rooms**. |
| `CACHE_AREAS` | `train` (default) caches the five training Areas; `all` builds a shared cache for six-fold experiments. All 272 source rooms are prepared in either case. |
| `TEACHER_BATCH_SIZE`, `AGGREGATION_DEVICE` | Default `4`, `auto`: batch DINOv2 images and accumulate on GPU when memory permits; otherwise accumulate on CPU. Lower the batch size if teacher inference runs out of memory. |
| `LABEL_PERCENT`, `SUBSET_SEED` | `25` or `100`; shared subset seed. Area 5 uses **51 or 204 labeled rooms**. Distillation uses the same pool in both cases. |
| `GPU_ID` | One physical GPU; processes see it as `cuda:0`. |
| `RUN_NAME` | A fresh experiment/fold name; outputs go under `DB_ROOT/pix2point-runs`. |
| `WORK_ROOT`, `CUDA_HOME` | Dedicated environments/DITR checkout; CUDA 12.4 toolkit for fresh builds. |
| `TRAIN_PYTHON`, `PREP_PYTHON`, input/cache paths | Optional overrides for prepared environments and assets. |
| Seed, epochs, batch, points, workers | Optional shared settings. Default distillation budget is 64 × pool size; supervised budget is 64 × labeled-room count. Validation uses 20 blocks per held-out room. |

`pipeline.env` is an ignored, trusted Bash file. Setup creates isolated environments, installs the pinned DITR dependencies and prepares pinned DINOv2-S weights. Preprocessing code is included in this checkout. Compatible existing assets are verified and reused; the launcher protects previous outputs and stops on errors.

| Command | Runs |
|---|---|
| `all` | setup → prepare → cache → split → distill → fine-tune → scratch → evaluate both |
| `setup` / `prepare` / `cache` / `split` | Software/teacher setup, all 272 source rooms, teacher targets, or one fold manifest |
| `train` | Distillation → fine-tuning → scratch |
| `distill` / `finetune` / `scratch` | One training stage; add `--resume` for its existing launcher run |
| `evaluate` | Full-point evaluation of both selected supervised checkpoints |

The full preset uses GPU geometry. Direct `python -m aligned_data cache-all` runs
keep CPU geometry/aggregation and batch size 1 by default; add
`--geometry-device cuda:0 --teacher-batch-size 4 --aggregation-device auto` to opt in.
`--areas 1 2 3 4 6` limits teacher generation; omitting it processes all Areas.

## Protocol and code

The full preset holds out one complete area. Distillation uses verified targets from the other five; fine-tuning and scratch share the selected 25% or 100% labeled subset. As in the [Pointcept area-holdout protocol](https://github.com/Pointcept/Pointcept/blob/main/configs/s3dis/semseg-pt-v3m1-0-base.py), validation checkpoint selection and final full-point reporting use the same held-out area. Labeled rooms are selected by a fixed hash ranking and rounded up; `SUBSET_SEED` is independent of training `SEED`. Distillation uses only training rooms with verified targets; every room without same-room registered views is explicitly listed in the split. Other custom splits remain disjoint.

Shared targets use frozen **DINOv2-S**, 518×518 images, **0.2 m** depth tolerance, **bilinear sampling**, and **view averaging followed by L2 normalization**. Mixed target policies are rejected. Transfer uses `encoder_last.pth`; supervised checkpoints use the best validation mIoU. Final reports include every point and record the actual evaluation seed and fragment settings.

**Raw rows → camera/depth visibility → DINOv2-S cache → masked distillation → encoder transfer → fine-tuning/scratch → full-point metrics.** Area 5 combines `area_5a` and `area_5b` with the official camera correction. Original point IDs, raw files and vendor code are preserved.

| Location | Purpose |
|---|---|
| `src/aligned_data/` | Source preparation, camera geometry, frozen teacher and verified caches |
| `src/ditr_dgcnn/{splits,protocol,metrics}.py` | Fold validation, split generation, full-point metrics and six-fold aggregation |
| `src/ditr_dgcnn/{cache,data,model,trainer,checkpoint,runtime}.py` | Cached targets, preserved DGCNN and official DITR training lifecycle |
| `scripts/run_cached_pipeline.sh`, `configs/cached_dgcnn/` | Launcher, editable presets and matched stage configs |

The original `pipeline.env.example` keeps the Area 3 configuration; use one epoch per stage for a short smoke test.

See the [runbook](docs/cached_dgcnn_baseline.md#full-s3dis-protocol) for individual commands, six-fold aggregation, legacy Area 3/custom presets and recorded results. Data, weights and outputs stay outside Git. Earlier team work is in the [midterm overview](docs/midterm_overview.md) and [workplan](docs/workplan.md).

## Final study: shared main preparation and split

This branch includes main's source preparation, teacher caching and `s3dis-area-holdout` v2 protocol through `9657eef`. All final conditions consume the same generated manifest. Set `S3DIS_SPLIT` or pass `--split-manifest`; private final-study manifests remain rejected. The 25% subset uses the shared hash ranking with subset seed 0. See [shared setup](docs/final-common-split.md) to prepare data in this checkout, reuse verified caches and select manifests without starting baseline training.
